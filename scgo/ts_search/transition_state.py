"""Utilities for finding transition states with NEB and path interpolation."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (
    Calculator,
    CalculatorSetupError,
    PropertyNotImplementedError,
)
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLengths
from ase.io import read
from ase.io.formats import UnknownFileTypeError
from ase.mep import NEB
from ase.mep.neb import idpp_interpolate
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation, Slerp

from scgo.algorithms.partition_metadata import (
    extract_constraint_index_lists,
    reconstruct_constraints_from_index_lists,
)
from scgo.ase_ga_patches.mutations._projection import project_steric_and_connectivity
from scgo.calculators import torchsim_helpers as _tsh
from scgo.calculators.inner_calculator import InnerDelegatingCalculator
from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    DEFAULT_NEB_TANGENT_METHOD,
    NEB_RIGID_FRAGMENT_TOLERANCE_A,
    is_auto_sentinel,
)
from scgo.constants import (
    MAX_SPURIOUS_NEB_BARRIER_EV as MAX_SPURIOUS_NEB_BARRIER_EV,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGONotImplementedError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    get_covalent_radius,
    mean_covalent_bond_length,
)
from scgo.initialization.geometry_helpers import union_find_components_from_edges
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.provenance import output_json_provenance
from scgo.pair_selection_defaults import (
    resolve_max_endpoint_mismatch,
    resolve_pair_selection_gates,
)
from scgo.system_types import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
    normalize_cluster_adsorbate_target_mode,
)
from scgo.ts_search.neb_endpoints import (
    _align_fixbondlengths_to_reactant,
    apply_endpoint_constraints_to_band,
    prepare_neb_endpoints,
)
from scgo.ts_search.neb_surface import (
    _LATTICE_SCORE_TIE_A,
    HESSIAN_MAX_MOBILE,
    _bond_edge_set,
    _cell_array,
    _central_band_tangent,
    _compact_bonded_positions,
    _effective_mic_pbc,
    _has_periodic_bonded_component,
    _inplane_lattice_shifts,
    _inplane_periodic_axes,
    _mobile_hessian_indices,
    _mobile_intact_components,
    _pbc_for_mic_alignment,
    _requires_surface_pbc_alignment,
    apply_inplane_symmetry,
    classify_band,
    consistent_product_positions,
    constrained_vibrational_spectrum,
    ensure_symmetry_copy_energy,
    finite_difference_hessian,
    inplane_symmetry_operations,
    symmetry_anchor_center,
    unwrap_breaks_mic,
)
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.comparators import (
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    get_shared_mobile_atom_indices,
    resolve_pair_cor_max,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    find_mic_fast,
    pairwise_distances,
    rotation_matrix_a_to_b,
    triu_indices_cached,
    unwrap_fragment_positions,
)
from scgo.utils.geometry_math import (
    kabsch_rotation as _kabsch_rotation,
)
from scgo.utils.helpers import (
    copy_atoms,
    extract_energy_from_atoms,
    extract_fixatoms_indices,
    perform_local_relaxation,
    prepare_atoms_for_xyz_export,
)
from scgo.utils.helpers import (
    finite_float_or_none as _finite_float_or_none,
)
from scgo.utils.logging import (
    get_logger,
    log_debug_v,
    log_warning_v,
)
from scgo.utils.output_paths import _validate_path_segment
from scgo.utils.phase_logging import format_count_of
from scgo.utils.search_budget import auto_niter_ts
from scgo.utils.timing_report import (
    build_timing_payload,
    log_timing_summary,
    write_timing_file,
)
from scgo.utils.torchsim_policy import (
    is_uma_like_calculator,
    is_upet_like_calculator,
    require_torchsim,
    require_torchsim_fairchem,
    require_torchsim_upet,
)
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
    resolve_hessian_max_mobile,
)
from scgo.utils.validation import validate_atoms, validate_calculator_attached

logger = get_logger(__name__)

# Below this aligned endpoint motion a pair is the same minimum up to
# permutation / symmetry: no path exists, so the band can never relax onto an
# interior saddle (all images coincide; IDPP and linear are identical). Such
# pairs are rejected before any GPU NEB budget is spent on them.
MIN_NEB_ENDPOINT_DISPLACEMENT_A: float = 0.30

# Shared unexpected per-pair runtime exceptions (``SCGORuntimeError`` inherits
# from ``RuntimeError``).
_UNEXPECTED_PAIR_ERRORS: tuple[type[Exception], ...] = (
    RuntimeError,
    ValueError,
    OSError,
)
_HESSIAN_RECOVERABLE_ERRORS: tuple[type[Exception], ...] = (
    NotImplementedError,
    SCGONotImplementedError,
    RuntimeError,
    ValueError,
    OSError,
)

# Pre-climb Stage-1 defaults shared by ASE NEB and TorchSim batched FIRE NEB.
_NEB_STAGE1_ASE_MIN_FMAX: float = 0.15
_NEB_STAGE1_TORCHSIM_MIN_FMAX: float = 0.30
_NEB_STAGE1_TORCHSIM_MAX_STEPS_CAP: int = 200
_FROZEN_CORE_POLISH_STEPS: int = 80
_IDPP_STERIC_CLASH_FACTOR: float = 0.55


class _Unset(Enum):
    """Sentinel distinguishing omitted optional arguments from ``None``."""

    TOKEN = "unset"


_UNSET = _Unset.TOKEN


@dataclass
class UnexpectedPairErrorTracker:
    """Track unexpected per-pair runtime exceptions and escalate total failure."""

    count: int = 0
    all_oom: bool = True
    last_error: str | None = None

    def record(self, exc: Exception) -> None:
        """Record an unexpected runtime exception for one NEB pair."""
        self.count += 1
        if not is_cuda_oom_error(exc):
            self.all_oom = False
        self.last_error = f"{type(exc).__name__}: {exc}"

    def raise_if_all_failed(
        self,
        n_attempted: int,
        *,
        label: str = "TS",
    ) -> None:
        """Raise ``SCGORuntimeError`` if all ``n_attempted`` items failed unexpectedly."""
        if (
            self.count > 0
            and n_attempted > 0
            and self.count >= n_attempted
            and not self.all_oom
        ):
            raise SCGORuntimeError(
                f"All {n_attempted} attempted {label} pair(s) failed with unexpected "
                f"runtime exceptions (last error: {self.last_error})"
            )

    def raise_if_all_attempted_failed(
        self,
        results: Sequence[dict[str, Any]],
        *,
        label: str = "TS",
    ) -> None:
        """Raise ``SCGORuntimeError`` if every attempted pair failed unexpectedly."""
        n_attempted = sum(
            1 for r in results if not r.get("resumed") and r.get("status") != "skipped"
        )
        self.raise_if_all_failed(n_attempted, label=label)


def is_verified_first_order_saddle(result: Mapping[str, Any]) -> bool:
    """Return True iff ``result`` carries a verified first-order saddle count (``1``).

    Strictly rejects ``None``, ``bool`` (since ``isinstance(True, int)``), non-integer
    values, and any integer count other than ``1``.
    """
    n_imag = result.get("n_imaginary_modes")
    if isinstance(n_imag, bool) or not isinstance(n_imag, (int, np.integer)):
        return False
    return int(n_imag) == 1


def _is_torchsim_band_unusable(out: Any) -> tuple[bool, str | None, bool]:
    """Return ``(is_unusable, reason, is_runtime_failure)`` for a TorchSim NEB output.

    A band is unusable (must be marked ``"failed"`` without running
    ``_finalize_neb_result``) when forces or ``final_fmax`` are non-finite,
    the batch never ran (error text present with zero ``force_calls`` and zero
    ``steps_taken``), or ``out.failed`` is True.

    ``is_runtime_failure`` is True for hard runtime failures (``batch_never_ran``
    or ``out.failed`` when not simply non-finite forces) so callers can record
    them in :class:`UnexpectedPairErrorTracker`.
    """
    error_text = str(getattr(out, "error", None) or "")
    final_fmax = getattr(out, "final_fmax", None)
    force_calls = int(getattr(out, "force_calls", 0) or 0)
    steps_taken = int(getattr(out, "steps_taken", 0) or 0)
    failed = bool(getattr(out, "failed", False))

    batch_never_ran = bool(error_text and force_calls == 0 and steps_taken == 0)
    forces_non_finite = "non-finite" in error_text.lower() or (
        final_fmax is not None and not math.isfinite(float(final_fmax))
    )
    if forces_non_finite:
        return True, "non-finite forces", False
    if batch_never_ran:
        return True, "no steps taken", True
    if failed:
        return True, "hard failure", True
    return False, None, False


def _validate_neb_endpoint_species(
    atoms1: Atoms,
    atoms2: Atoms,
    *,
    require_same_order: bool,
) -> None:
    """Validate NEB endpoint lengths, stoichiometry, and optional species order."""
    if len(atoms1) != len(atoms2):
        raise SCGOValidationError(
            f"Atoms objects have different lengths: {len(atoms1)} vs {len(atoms2)}"
        )
    if not np.array_equal(np.sort(atoms1.numbers), np.sort(atoms2.numbers)):
        raise SCGOValidationError(
            "NEB endpoints have different chemical compositions: "
            f"{atoms1.get_chemical_symbols()} vs {atoms2.get_chemical_symbols()}"
        )
    if require_same_order and not np.array_equal(atoms1.numbers, atoms2.numbers):
        raise SCGOValidationError(
            "NEB endpoints have mismatched species ordering "
            "(enable align_endpoints=True or reorder endpoints): "
            f"{atoms1.get_chemical_symbols()} vs {atoms2.get_chemical_symbols()}"
        )


def _resolve_saddle_gate_opts(
    neb_cfg: NebRunConfig | None,
    require_first_order_saddle: bool | None,
    hessian_max_mobile: int | None | _Unset,
) -> tuple[bool, int | None]:
    """Resolve ``(require_first_order_saddle, hessian_max_mobile)`` from args or ``neb_cfg``."""
    eff_req = (
        (neb_cfg.require_first_order_saddle if neb_cfg is not None else True)
        if require_first_order_saddle is None
        else bool(require_first_order_saddle)
    )
    eff_cap = resolve_hessian_max_mobile(
        (neb_cfg.hessian_max_mobile if neb_cfg is not None else HESSIAN_MAX_MOBILE)
        if isinstance(hessian_max_mobile, _Unset)
        else hessian_max_mobile
    )
    return eff_req, eff_cap


def _make_neb_hessian_evaluators(
    *,
    relaxer: Any | None = None,
    calculator: Calculator | None = None,
) -> tuple[
    Callable[[list[Atoms]], list[np.ndarray]],
    Callable[[Atoms], np.ndarray | None],
]:
    """Build ``(force_fn, hessian_fn)`` callbacks for post-NEB saddle verification."""

    def _force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
        if relaxer is not None:
            return _forces_from_relaxer(relaxer, displaced)
        out: list[np.ndarray] = []
        for img in displaced:
            img.calc = calculator
            out.append(np.asarray(img.get_forces(apply_constraint=False), dtype=float))
        return out

    def _hessian_fn(ts_img: Atoms) -> np.ndarray | None:
        backend = relaxer if relaxer is not None else calculator
        get_h = getattr(backend, "get_hessian", None)
        if not callable(get_h):
            return None
        raw = get_h(ts_img)
        return None if raw is None else np.asarray(raw, dtype=float)

    return _force_fn, _hessian_fn


TS_MECHANISM_FLOAT_KEYS: tuple[str, ...] = (
    "endpoint_core_rms",
    "endpoint_ads_hop",
    "ts_core_rms",
    "ts_mode_core_weight",
    "ts_mode_adsorbate_weight",
)
TS_MECHANISM_KEYS: tuple[str, ...] = ("ts_mechanism", *TS_MECHANISM_FLOAT_KEYS)


def _detach_calc(atoms: Atoms | None) -> None:
    """Remove calculator from structure when present."""
    if atoms is None:
        return
    atoms.calc = None


def _detach_result_calculators(result: Mapping[str, Any]) -> None:
    """Remove calculators from all structure entries on a TS result dict."""
    for key in ("transition_state", "reactant_structure", "product_structure"):
        _detach_calc(result.get(key))


def _validate_safe_id(value: str, label: str) -> str:
    """Require ``value`` to be a safe single path segment containing no ``..``."""
    safe = _validate_path_segment(value, label)
    if ".." in safe:
        raise SCGOValidationError(f"{label} must not contain '..': {value!r}")
    return safe


def _clear_cached_energy_tags(atoms: Atoms) -> None:
    """Clear stale energy and force metadata after transforming atomic coordinates."""
    tags = atoms.info.get("key_value_pairs")
    if isinstance(tags, dict):
        tags.pop("raw_score", None)
        tags.pop("potential_energy", None)
    atoms.info.pop("raw_score", None)
    atoms.info.pop("potential_energy", None)
    atoms.arrays.pop("forces", None)
    atoms.calc = None


def neb_max_atom_force(neb_forces: np.ndarray | list[float]) -> float:
    """ASE-compatible fmax: maximum per-atom Euclidean force norm."""
    forces = np.asarray(neb_forces, dtype=float).reshape(-1, 3)
    if forces.size == 0:
        return 0.0
    return float(np.linalg.norm(forces, axis=1).max())


def attach_singlepoint_from_relax_output(
    atoms: Atoms,
    energy: float,
    relaxed_atoms: Atoms,
    *,
    require_forces: bool = True,
) -> None:
    """Attach ``SinglePointCalculator`` to ``atoms`` from one ``relax_batch`` result.

    Also stores ``potential_energy`` in atoms metadata so barrier finalize can
    still read energies if ASE invalidates the SinglePoint after a FIRE step.
    """
    energy_f = float(energy)
    forces = relaxed_atoms.arrays.get("forces")
    if forces is None and relaxed_atoms.calc is not None:
        with contextlib.suppress(AttributeError, NotImplementedError):
            forces = relaxed_atoms.get_forces()
    if forces is not None and getattr(forces, "size", 0) > 0:
        atoms.calc = SinglePointCalculator(atoms, energy=energy_f, forces=forces)
        set_tags(atoms, potential_energy=energy_f, raw_score=-energy_f)
        return
    if require_forces:
        raise SCGORuntimeError(
            "TorchSim did not return forces. Ensure the model is loaded with compute_forces=True."
        )
    atoms.calc = SinglePointCalculator(atoms, energy=energy_f)
    set_tags(atoms, potential_energy=energy_f, raw_score=-energy_f)


def compute_ts_statistics(
    ts_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute consistent success/convergence/barrier statistics."""
    successful = [r for r in ts_results if r.get("status") == "success"]
    barriers = [
        float(r["barrier_height"])
        for r in successful
        if r.get("barrier_height") is not None
        and math.isfinite(float(r["barrier_height"]))
    ]
    n_ok = len(successful)
    return {
        "total_ts_found": n_ok,
        "converged_ts": sum(1 for r in successful if r.get("neb_converged")),
        "successful_ts": n_ok,
        "min_barrier": float(min(barriers)) if barriers else None,
        "max_barrier": float(max(barriers)) if barriers else None,
        "avg_barrier": float(sum(barriers) / len(barriers)) if barriers else None,
    }


def _image_potential_energy(atoms: Atoms) -> float:
    """Return image energy from attached calculator, or cached metadata when detached.

    A stale or incomplete attached calculator (e.g. a ``SinglePointCalculator``
    invalidated by a geometry change) fails closed with ``SCGORuntimeError``
    rather than silently returning stale metadata tags.
    """
    if atoms.calc is not None:
        try:
            return float(atoms.get_potential_energy())
        except (PropertyNotImplementedError, AttributeError) as exc:
            raise SCGORuntimeError(
                'The property "energy" is not available on NEB image calculator '
                "(calculator results are missing or stale for the current geometry)."
            ) from exc
    stored = get_tag(atoms, "potential_energy", default=None)
    if stored is not None:
        return float(stored)
    extracted = extract_energy_from_atoms(atoms)
    if extracted is not None:
        return float(extracted)
    raise SCGORuntimeError(
        'The property "energy" is not available on NEB image '
        "(no calculator energy and no cached potential_energy metadata)."
    )


def _image_has_cached_forces(img: Atoms) -> bool:
    """True when ``img`` has an active calculator returning cached PES forces."""
    calc = img.calc
    if calc is None:
        return False
    with contextlib.suppress(
        PropertyNotImplementedError,
        CalculatorSetupError,
        AttributeError,
        ValueError,
    ):
        return calc.get_forces(img) is not None
    return False


def calculate_structure_similarity(
    atoms1: Atoms,
    atoms2: Atoms,
    tolerance: float = DEFAULT_COMPARATOR_TOL,
    pair_cor_max: float | str | None = "auto",
    *,
    ignore_fixed_atoms: bool = True,
    use_mic: bool = False,
    n_slab: int | None = None,
    comparator: PureInteratomicDistanceComparator | None = None,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = 1.0,
    index_window: tuple[int, int] | None = None,
) -> tuple[float, float, bool]:
    """Return ``(cum_diff, max_diff, are_similar)`` for two Atoms objects.

    When ``blocks`` is given it supersedes the mobile-index slicing: the full
    structures are compared with a block-aware weighted comparator.

    When ``index_window`` is ``(start, stop)``, fingerprints are computed on that
    absolute window of the parent structures (cache-friendly; no Atoms slice).

    Raises:
        SCGOValidationError: If the two structures have different atom counts.
    """
    if len(atoms1) != len(atoms2):
        raise SCGOValidationError(
            f"Atoms objects have different lengths: {len(atoms1)} vs {len(atoms2)}"
        )

    def _scored(
        comp: PureInteratomicDistanceComparator, left: Atoms, right: Atoms
    ) -> tuple[float, float, bool]:
        cum_diff, max_diff = comp.get_differences(left, right)
        return cum_diff, max_diff, cum_diff < comp.tol and max_diff < comp.pair_cor_max

    def _base_settings_match(
        comp: PureInteratomicDistanceComparator, resolved_pair_cor: float
    ) -> bool:
        return (
            comp.tol == tolerance
            and comp.pair_cor_max == resolved_pair_cor
            and bool(comp.mic) == bool(use_mic)
        )

    is_auto_pcor = is_auto_sentinel(pair_cor_max, include_none=True)

    if blocks is not None:
        active_syms_b: list[str] | None = None
        if is_auto_pcor:
            all_syms1 = atoms1.get_chemical_symbols()
            active_syms_b = [
                all_syms1[i]
                for block in blocks.blocks
                if float((component_weights or {}).get(block.role, 1.0)) > 0.0
                for i in block.indices
                if 0 <= i < len(all_syms1)
            ] or all_syms1
        resolved_pair_cor = resolve_pair_cor_max(
            pair_cor_max, symbols=active_syms_b, ts_mode=True
        )
        block_comparator = comparator
        expected_weights = dict(component_weights or {})
        if (
            block_comparator is None
            or not _base_settings_match(block_comparator, resolved_pair_cor)
            or block_comparator.blocks != blocks
            or block_comparator.component_weights != expected_weights
            or block_comparator.cross_weight != cross_weight
        ):
            block_comparator = PureInteratomicDistanceComparator(
                n_top=len(atoms1),
                tol=tolerance,
                pair_cor_max=resolved_pair_cor,
                mic=use_mic,
                blocks=blocks,
                component_weights=component_weights,
                cross_weight=cross_weight,
            )
        return _scored(block_comparator, atoms1, atoms2)

    def _window_comparator(
        start: int, stop: int, n_total: int, resolved_pair_cor: float
    ) -> PureInteratomicDistanceComparator:
        if (
            comparator is not None
            and comparator.blocks is None
            and _base_settings_match(comparator, resolved_pair_cor)
        ):
            if comparator.index_start == start and comparator.index_stop == stop:
                return comparator
            if (
                comparator.index_start is None
                and comparator.index_stop is None
                and stop == n_total
                and (
                    comparator.n_top == stop - start
                    or (start == 0 and comparator.n_top == 0)
                )
            ):
                return comparator
        return PureInteratomicDistanceComparator(
            n_top=0,
            tol=tolerance,
            pair_cor_max=resolved_pair_cor,
            mic=use_mic,
            index_start=start,
            index_stop=stop,
        )

    if index_window is not None:
        start, stop = int(index_window[0]), int(index_window[1])
        win_syms = atoms1.get_chemical_symbols()[start:stop] if is_auto_pcor else None
        resolved_pair_cor = resolve_pair_cor_max(
            pair_cor_max, symbols=win_syms, ts_mode=True
        )
        return _scored(
            _window_comparator(start, stop, len(atoms1), resolved_pair_cor),
            atoms1,
            atoms2,
        )

    if ignore_fixed_atoms:
        comparison_indices = get_shared_mobile_atom_indices(
            atoms1,
            atoms2,
            n_slab=n_slab,
        )
    else:
        comparison_indices = np.arange(len(atoms1), dtype=int)

    cmp_syms: list[str] | None = None
    if is_auto_pcor:
        all_syms1 = atoms1.get_chemical_symbols()
        cmp_syms = [all_syms1[int(i)] for i in comparison_indices]
    resolved_pair_cor = resolve_pair_cor_max(
        pair_cor_max, symbols=cmp_syms, ts_mode=True
    )

    is_contiguous = (
        comparison_indices.size > 0
        and int(comparison_indices[-1]) - int(comparison_indices[0]) + 1
        == int(comparison_indices.size)
        and bool(np.all(np.diff(comparison_indices) == 1))
    )
    if is_contiguous:
        start = int(comparison_indices[0])
        stop = int(comparison_indices[-1]) + 1
        return _scored(
            _window_comparator(start, stop, len(atoms1), resolved_pair_cor),
            atoms1,
            atoms2,
        )

    atoms1_cmp = atoms1[comparison_indices]
    atoms2_cmp = atoms2[comparison_indices]

    if (
        comparator is None
        or comparator.blocks is not None
        or comparator.index_start is not None
        or comparator.index_stop is not None
        or not _base_settings_match(comparator, resolved_pair_cor)
        or comparator.n_top != len(atoms1_cmp)
    ):
        comparator = PureInteratomicDistanceComparator(
            n_top=len(atoms1_cmp),
            tol=tolerance,
            pair_cor_max=resolved_pair_cor,
            mic=use_mic,
        )

    return _scored(comparator, atoms1_cmp, atoms2_cmp)


def _local_distance_fingerprints(
    atoms: Atoms,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | list[bool] | None = None,
) -> np.ndarray:
    """Return per-atom sorted distance fingerprint (shape: n_atoms x (n_atoms-1)).

    When ``cell`` and ``pbc`` are provided, uses minimum-image distances.
    """
    pos = atoms.get_positions()
    n = len(atoms)
    if n < 2:
        return np.zeros((n, 0), dtype=float)
    use_mic = cell is not None and pbc is not None
    d = pairwise_distances(pos, cell=cell, pbc=pbc, use_mic=use_mic)
    d.sort(axis=1)
    return d[:, 1:]


def _mic_matching_context(
    reactant: Atoms,
    *,
    n_slab: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (cell, pbc) for MIC-aware fingerprint matching, or (None, None)."""
    if not _requires_surface_pbc_alignment(reactant, n_slab=n_slab):
        return None, None
    return _cell_array(reactant.cell), _pbc_for_mic_alignment(reactant.pbc)


def _hungarian_per_species(
    nums1: np.ndarray,
    nums2: np.ndarray,
    cost_fn: Callable[[list[int], list[int]], np.ndarray],
    *,
    indices: Sequence[int] | None = None,
    error_prefix: str = "endpoint match",
) -> tuple[list[int], float]:
    """Solve per-species ``linear_sum_assignment`` on ``indices`` (default all)."""
    n = len(nums1)
    if len(nums2) != n:
        raise SCGOValidationError(f"{error_prefix}: length mismatch")
    active = list(range(n)) if indices is None else [int(i) for i in indices]
    mapping = list(range(n))
    total = 0.0
    for z in sorted({int(nums1[i]) for i in active}):
        idx1 = [i for i in active if int(nums1[i]) == z]
        idx2 = [i for i in active if int(nums2[i]) == z]
        if len(idx1) != len(idx2):
            raise SCGOValidationError(f"{error_prefix}: composition mismatch")
        cost = cost_fn(idx1, idx2)
        rows, cols = linear_sum_assignment(cost)
        for ri, ci in zip(rows, cols, strict=True):
            mapping[idx1[ri]] = idx2[ci]
            total += float(cost[ri, ci])
    return mapping, total


def _match_atoms_by_fingerprint(
    a1: Atoms,
    a2: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    fp1: np.ndarray | None = None,
    fp2: np.ndarray | None = None,
) -> list[int]:
    """Return mapping such that mapped_idx[i] is index in ``a2`` matching atom i in ``a1``."""
    if len(a1) != len(a2):
        raise SCGOValidationError("Atoms objects have different lengths")
    fp1_all = (
        fp1
        if fp1 is not None
        else _local_distance_fingerprints(a1, cell=mic_cell, pbc=mic_pbc)
    )
    fp2_all = (
        fp2
        if fp2 is not None
        else _local_distance_fingerprints(a2, cell=mic_cell, pbc=mic_pbc)
    )
    mapping, _total = _hungarian_per_species(
        a1.numbers,
        a2.numbers,
        lambda idx1, idx2: np.linalg.norm(
            fp1_all[idx1][:, None, :] - fp2_all[idx2][None, :, :], axis=2
        ),
        error_prefix="Composition mismatch during endpoint matching",
    )
    return mapping


def _hungarian_species_order(
    pos1: np.ndarray,
    pos2: np.ndarray,
    nums1: np.ndarray,
    nums2: np.ndarray,
    *,
    squared: bool,
) -> tuple[np.ndarray, float]:
    """Map each atom of ``pos1`` onto ``pos2`` within each element."""
    if len(pos1) != len(pos2):
        raise SCGOValidationError("spatial block match: length mismatch")

    def _cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
        delta = pos1[idx1][:, None, :] - pos2[idx2][None, :, :]
        return (
            np.sum(delta * delta, axis=-1)
            if squared
            else np.linalg.norm(delta, axis=-1)
        )

    mapping, total = _hungarian_per_species(
        nums1, nums2, _cost, error_prefix="spatial block match"
    )
    return np.asarray(mapping, dtype=int), total


def _permute_atoms_block_to_match(
    a1_block: Atoms,
    a2_block: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    method: str = "fingerprint",
    max_lattice_shift: int = 1,
    fp1: np.ndarray | None = None,
    fp2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, atomic_numbers) for a2_block permuted to match a1_block.

    ``method``:
    - ``"fingerprint"``: local-distance fingerprints (rotation-robust).
    - ``"spatial"``: Hungarian on Cartesian distances. On a periodic cell the
      whole block shares one lattice image, chosen jointly with the permutation.
    """
    if method == "spatial":
        positions, numbers, _shift = _permute_atoms_block_spatially(
            a1_block,
            a2_block,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            max_lattice_shift=max_lattice_shift,
        )
        return positions, numbers
    if method != "fingerprint":
        raise SCGOValidationError(f"Unknown block permute method: {method!r}")
    mapping = _match_atoms_by_fingerprint(
        a1_block, a2_block, mic_cell=mic_cell, mic_pbc=mic_pbc, fp1=fp1, fp2=fp2
    )
    pos2 = a2_block.get_positions()
    nums2 = a2_block.numbers
    return pos2[mapping], nums2[mapping]


def _permute_atoms_block_spatially(
    a1_block: Atoms,
    a2_block: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    max_lattice_shift: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute a2 onto a1 by one shared lattice image and a Cartesian assignment.

    Independent minimum-image distances let a wrapped atom of a dimer look
    closer to the wrong partner. The block is first made internally contiguous,
    then each candidate lattice vector is applied to every atom and the
    permutation is chosen from Cartesian distances. The third value is that
    shared translation, or zeros when there is no periodic cell. Gas matching
    (no MIC cell) keeps the historical sum-of-distances assignment and does
    not translate.
    """
    if len(a1_block) != len(a2_block):
        raise SCGOValidationError("spatial block match: length mismatch")
    pos1 = np.asarray(a1_block.get_positions(), dtype=float)
    pos2 = np.asarray(a2_block.get_positions(), dtype=float)
    nums1 = np.asarray(a1_block.numbers)
    nums2 = np.asarray(a2_block.numbers)
    no_shift = np.zeros(3, dtype=float)
    if mic_cell is None or mic_pbc is None or not bool(np.any(mic_pbc)):
        order, _cost = _hungarian_species_order(pos1, pos2, nums1, nums2, squared=False)
        return pos2[order], nums2[order], no_shift

    if _has_periodic_bonded_component(
        a1_block, pbc=mic_pbc
    ) or _has_periodic_bonded_component(a2_block, pbc=mic_pbc):
        # Percolating 2D periodic slab layers cannot be unwrapped into one finite
        # molecule; match each species by squared minimum-image distance and place
        # each matched atom on the nearest periodic image to its reactant site.
        def _mic_sq_cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
            d = pairwise_distances(
                pos1[idx1], pos2[idx2], cell=mic_cell, pbc=mic_pbc, use_mic=True
            )
            return d * d

        mapping, _total = _hungarian_per_species(
            nums1, nums2, _mic_sq_cost, error_prefix="spatial block match"
        )
        order_arr = np.asarray(mapping, dtype=int)
        mic_win, _ = find_mic_fast(pos2[order_arr] - pos1, mic_cell, mic_pbc)
        return pos1 + np.asarray(mic_win, dtype=float), nums2[order_arr], no_shift

    pos2 = _compact_bonded_positions(a2_block, pbc=mic_pbc)
    axis_a, axis_b = _inplane_periodic_axes(mic_pbc)
    shifts = _shared_image_candidates(
        pos1,
        pos2,
        list(range(len(pos2))),
        mic_cell,
        mic_pbc,
        axis_a=axis_a,
        axis_b=axis_b,
        max_shift=max(0, int(max_lattice_shift)),
    )
    best_cost = float("inf")
    best_pos = pos2
    best_order = np.arange(len(pos2))
    best_shift = no_shift
    for shift in shifts:
        shifted = pos2 + shift
        order, cost = _hungarian_species_order(
            pos1, shifted, nums1, nums2, squared=True
        )
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_pos = shifted
            best_order = order
            best_shift = np.asarray(shift, dtype=float)
    return best_pos[best_order], nums2[best_order], best_shift


def _match_adsorbate_fragments_by_com(
    a1_ads: Atoms,
    a2_ads: Atoms,
    fragment_lengths: list[int],
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute product adsorbate atoms so fragments match reactant by COM, then fingerprint."""
    n_ads = len(a1_ads)
    if len(a2_ads) != n_ads:
        raise SCGOValidationError("adsorbate fragment match: length mismatch")
    if sum(int(x) for x in fragment_lengths) != n_ads:
        raise SCGOValidationError(
            "adsorbate_fragment_lengths must sum to adsorbate atom count "
            f"(sum={sum(int(x) for x in fragment_lengths)}, n_ads={n_ads})"
        )
    if any(int(x) <= 0 for x in fragment_lengths):
        raise SCGOValidationError("adsorbate_fragment_lengths must be positive")

    # Single fragment: fall back to ordinary block matching.
    if len(fragment_lengths) <= 1:
        return _permute_atoms_block_to_match(
            a1_ads, a2_ads, mic_cell=mic_cell, mic_pbc=mic_pbc
        )

    # Match fragments globally via Hungarian assignment over COM distances,
    # allowing assignments only between fragments with identical length and composition.
    r_pos = a1_ads.get_positions()
    p_pos = a2_ads.get_positions()
    r_num = a1_ads.numbers
    p_num = a2_ads.numbers

    frag_slices: list[slice] = []
    off = 0
    for fl in fragment_lengths:
        frag_slices.append(slice(off, off + int(fl)))
        off += int(fl)
    r_slices = p_slices = frag_slices

    r_coms = [r_pos[s].mean(axis=0) for s in r_slices]

    n_frag = len(fragment_lengths)
    cost = np.full((n_frag, n_frag), np.inf, dtype=float)
    for i, rs in enumerate(r_slices):
        for j, ps in enumerate(p_slices):
            if int(fragment_lengths[i]) != int(fragment_lengths[j]):
                continue
            if sorted(r_num[rs].tolist()) != sorted(p_num[ps].tolist()):
                continue
            dlt = p_pos[ps].mean(axis=0) - r_coms[i]
            if mic_cell is not None and mic_pbc is not None and bool(np.any(mic_pbc)):
                dlt, _ = find_mic_fast(dlt.reshape(1, 3), mic_cell, mic_pbc)
                dlt = np.asarray(dlt, dtype=float).reshape(3)
            cost[i, j] = float(np.linalg.norm(dlt))

    try:
        if not np.isfinite(cost).any():
            raise ValueError("no compatible fragment pairs")
        rows, cols = linear_sum_assignment(cost)
        if not np.isfinite(cost[rows, cols]).all():
            raise ValueError("non-finite assignment cost")
    except ValueError as exc:
        logger.warning(
            "Adsorbate fragment COM matching infeasible (%s; lengths=%s); "
            "falling back to whole-block permutation",
            exc,
            fragment_lengths,
        )
        return _permute_atoms_block_to_match(
            a1_ads, a2_ads, mic_cell=mic_cell, mic_pbc=mic_pbc
        )

    out_pos = np.empty_like(p_pos)
    out_num = np.empty_like(p_num)
    for row_i, col_j in zip(rows.tolist(), cols.tolist(), strict=True):
        rs, ps = r_slices[int(row_i)], p_slices[int(col_j)]
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1_ads[rs], a2_ads[ps], mic_cell=mic_cell, mic_pbc=mic_pbc
        )
        out_pos[rs] = p_blk
        out_num[rs] = n_blk
    return out_pos, out_num


def _assign_atom_block(
    atoms: Atoms,
    start: int,
    stop: int,
    positions: np.ndarray,
    numbers: np.ndarray,
) -> None:
    """Write a contiguous position/number slice onto ``atoms`` in-place."""
    pos = atoms.get_positions().copy()
    nums = atoms.numbers.copy()
    pos[start:stop] = positions
    nums[start:stop] = numbers
    atoms.set_positions(pos, apply_constraint=False)
    atoms.numbers = nums


def _match_adsorbate_block(
    a1: Atoms,
    a2: Atoms,
    n_slab: int,
    n_core: int,
    n_ads: int,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
) -> None:
    """Permute product adsorbate atoms onto the reactant adsorbate (in-place)."""
    if n_ads <= 0:
        return
    t1 = int(n_slab) + int(n_core)
    t2 = t1 + int(n_ads)
    if adsorbate_fragment_lengths:
        p_blk, n_blk = _match_adsorbate_fragments_by_com(
            a1[t1:t2],
            a2[t1:t2],
            list(adsorbate_fragment_lengths),
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
        )
    else:
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1[t1:t2], a2[t1:t2], mic_cell=mic_cell, mic_pbc=mic_pbc
        )
    _assign_atom_block(a2, t1, t2, p_blk, n_blk)


def _fixed_atom_mask(atoms: Atoms) -> np.ndarray:
    """Return a boolean mask for atoms fixed by ``FixAtoms`` constraints."""
    mask = np.zeros(len(atoms), dtype=bool)
    fixed = extract_fixatoms_indices(atoms)
    if fixed:
        mask[list(fixed)] = True
    return mask


def _anchor_mask(
    atoms: Atoms,
    *,
    n_slab: int,
    fixed_mask: np.ndarray,
) -> np.ndarray:
    """Mask of atoms used to anchor periodic endpoint alignment (slab frame)."""
    n = len(atoms)
    if np.any(fixed_mask):
        return fixed_mask
    if n_slab > 0:
        anchor = np.zeros(n, dtype=bool)
        anchor[: min(n_slab, n)] = True
        return anchor
    return np.zeros(n, dtype=bool)


def _mobile_alignment_mask(
    anchor_mask: np.ndarray,
    *,
    n_slab: int,
    n_atoms: int,
) -> np.ndarray:
    """Atoms that may receive rigid alignment (not slab prefix, not anchored)."""
    mobile = np.ones(n_atoms, dtype=bool)
    if n_slab > 0:
        mobile[: min(n_slab, n_atoms)] = False
    mobile &= ~anchor_mask
    return mobile


def _lattice_translation_candidates(
    cell: np.ndarray,
    axis_a: int,
    axis_b: int,
    *,
    max_shift: int = 1,
) -> list[np.ndarray]:
    """Integer in-plane lattice translations (Cartesian vectors)."""
    return _inplane_lattice_shifts(cell, axis_a, axis_b, max_shift=max_shift)


def _unique_translation_vectors(
    shifts: list[np.ndarray], *, tol: float = 1e-6
) -> list[np.ndarray]:
    """Drop duplicate Cartesian shifts (grid vectors and MIC wraps coincide)."""
    kept: list[np.ndarray] = []
    for shift in shifts:
        vec = np.asarray(shift, dtype=float).reshape(3)
        if any(float(np.linalg.norm(vec - prev)) <= tol for prev in kept):
            continue
        kept.append(vec)
    return kept


def _cartesian_displacement_score(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """Return ``(max, rms)`` Cartesian displacement norms on ``mask``.

    Minimum-image distances are invariant to a lattice translation, so they
    cannot rank candidate cell images. The Cartesian norms can.
    """
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return 0.0, 0.0
    norms = np.linalg.norm(prod_pos[idx] - ref_pos[idx], axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(norms**2)))


def _displacement_score_improves(
    challenger: tuple[float, float],
    incumbent: tuple[float, float],
) -> bool:
    """True when ``challenger`` has a smaller max, or a tied max and smaller RMS."""
    if challenger[0] < incumbent[0] - _LATTICE_SCORE_TIE_A:
        return True
    maxima_tie = abs(challenger[0] - incumbent[0]) <= _LATTICE_SCORE_TIE_A
    return maxima_tie and challenger[1] < incumbent[1] - _LATTICE_SCORE_TIE_A


def _remove_anchor_origin_shift(
    ref_pos: np.ndarray,
    pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    anchor_mask: np.ndarray,
) -> np.ndarray:
    """Subtract the mean anchor MIC displacement, then pin anchors.

    The correction is one Cartesian shift of every atom, so a bonded deposit
    is not torn. Anchors are then overwritten with the reactant coordinates.
    """
    out = np.asarray(pos, dtype=float).copy()
    if not np.any(anchor_mask):
        return out
    disp_mic, _ = find_mic_fast(out[anchor_mask] - ref_pos[anchor_mask], cell, pbc)
    origin = np.mean(np.asarray(disp_mic, dtype=float), axis=0)
    out = out - origin
    out[anchor_mask] = ref_pos[anchor_mask]
    return out


def _shared_image_candidates(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    idx: list[int],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    *,
    axis_a: int,
    axis_b: int,
    max_shift: int,
) -> list[np.ndarray]:
    """In-plane lattice images, plus per-atom MIC wraps when ``max_shift >= 1``.

    ``max_shift == 0`` is only the zero vector, so a one-cell island stays on
    its stored image. With a wider grid, each atom's MIC wrap is also a shared
    shift, so a uniform translation of many cells is still found.
    """
    shifts = _lattice_translation_candidates(cell, axis_a, axis_b, max_shift=max_shift)
    if max_shift >= 1 and idx:
        index = np.asarray(idx, dtype=int)
        disp = prod_pos[index] - ref_pos[index]
        mic, _ = find_mic_fast(disp, cell, pbc)
        wrap = disp - np.asarray(mic, dtype=float)
        for vector in wrap:
            shifts.append(-np.asarray(vector, dtype=float))
    return _unique_translation_vectors(shifts)


def _collective_mobile_lattice_snap(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    components: list[list[int]],
    *,
    axis_a: int,
    axis_b: int,
    max_shift: int,
    enable_cell_remap: bool,
    score_mask: np.ndarray,
    anchor_mask: np.ndarray,
) -> np.ndarray:
    """Place each mobile component on one Cartesian lattice image.

    A bonded moiety shares one in-plane shift, ranked by Cartesian
    ``(max, rms)`` displacement. Lone adatoms keep per-atom MIC.
    """
    out = np.asarray(prod_pos, dtype=float).copy()
    if not components:
        if np.any(anchor_mask):
            out[anchor_mask] = ref_pos[anchor_mask]
        return out

    for comp in components:
        if len(comp) < 2:
            index = np.asarray(comp, dtype=int)
            disp_mic, _ = find_mic_fast(out[index] - ref_pos[index], cell, pbc)
            out[index] = ref_pos[index] + np.asarray(disp_mic, dtype=float)
            continue
        if not enable_cell_remap:
            continue
        rank_idx = [i for i in comp if bool(score_mask[i])]
        if not rank_idx:
            rank_idx = list(comp)
        comp_index = np.asarray(comp, dtype=int)
        base = out[comp_index].copy()
        local = {int(atom): k for k, atom in enumerate(comp_index)}
        rank_local = [local[i] for i in rank_idx]
        ref_rank = ref_pos[np.asarray(rank_idx, dtype=int)]
        shifts = _shared_image_candidates(
            ref_pos,
            out,
            comp,
            cell,
            pbc,
            axis_a=axis_a,
            axis_b=axis_b,
            max_shift=max_shift,
        )
        best_shift = np.zeros(3, dtype=float)
        best_score = (float("inf"), float("inf"))
        for shift in shifts:
            norms = np.linalg.norm(base[rank_local] + shift - ref_rank, axis=1)
            score = (float(np.max(norms)), float(np.sqrt(np.mean(np.square(norms)))))
            if _displacement_score_improves(score, best_score):
                best_score = score
                best_shift = shift
        out[comp_index] = base + best_shift

    if np.any(anchor_mask):
        out[anchor_mask] = ref_pos[anchor_mask]
    return out


def _core_alignment_mask(
    *,
    n_slab: int,
    n_core_mobile: int | None,
    n_atoms: int,
    mobile_mask: np.ndarray,
) -> np.ndarray:
    """Mask of core atoms used to drive rigid/PBC alignment when adsorbate blocks exist."""
    if n_core_mobile is None or int(n_core_mobile) <= 0:
        return mobile_mask
    core = np.zeros(n_atoms, dtype=bool)
    i0 = max(0, int(n_slab))
    i1 = min(n_atoms, i0 + int(n_core_mobile))
    core[i0:i1] = True
    core &= mobile_mask
    if not np.any(core):
        return mobile_mask
    return core


def _rematch_surface_same_species(
    reactant: Atoms,
    positions: np.ndarray,
    perm_mask: np.ndarray,
    *,
    cell: np.ndarray,
    pbc_mic: np.ndarray,
    use_mic_cost: bool,
    wrap_periodic_sheet: bool,
) -> np.ndarray:
    """Re-permute unconstrained same-species atoms in ``perm_mask`` to match ``reactant``."""
    out = np.asarray(positions, dtype=float).copy()
    locked: set[int] = set()
    for constraint in reactant.constraints:
        if isinstance(constraint, FixBondLengths):
            for pair in np.asarray(constraint.pairs, dtype=int):
                locked.update(int(x) for x in pair)
    idxs = [int(i) for i in np.flatnonzero(perm_mask) if int(i) not in locked]
    if len(idxs) < 2:
        return out
    nums = np.asarray(reactant.numbers, dtype=int)
    ref_pos = reactant.get_positions()

    def _cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
        if len(idx1) < 2:
            return np.zeros((len(idx1), len(idx2)), dtype=float)
        d = pairwise_distances(
            ref_pos[idx1], out[idx2], cell=cell, pbc=pbc_mic, use_mic=use_mic_cost
        )
        return d * d

    mapping, _total = _hungarian_per_species(
        nums, nums, _cost, indices=idxs, error_prefix="surface rematch"
    )
    reordered = out[[mapping[i] for i in idxs]]
    if wrap_periodic_sheet:
        dv_win, _ = find_mic_fast(reordered - ref_pos[idxs], cell, pbc_mic)
        reordered = ref_pos[idxs] + np.asarray(dv_win, dtype=float)
    out[idxs] = reordered
    return out


def _align_product_surface_pbc(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    enable_cell_remap: bool = True,
    max_lattice_shift: int = 1,
    n_core_mobile: int | None = None,
    allow_symmetry_copies: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    core_only_components: bool = False,
) -> tuple[np.ndarray, bool]:
    """Align product to reactant using lattice images and in-plane transforms.

    **Single surface NEB alignment entry point.** Serial (:func:`find_transition_state`),
    parallel (:func:`run_parallel_neb_search`), and :func:`interpolate_path` all route
    slab/periodic endpoint prep through this helper (not mobile-only Kabsch).

    Only energy-equivalent transforms are considered:
    - one shared in-plane lattice image per bonded mobile component, ranked by
      Cartesian displacement (minimum-image scores are blind to lattice shifts),
    - per-atom minimum-image wrapping of lone adatoms,
    - discrete slab-validated proper rotations and sub-supercell translations.

    When ``n_core_mobile`` is set, lattice-image / rotation scoring uses the core
    block while transforms still apply to all mobile atoms. When
    ``core_only_components`` is True (deferred adsorbate matching), intact
    components are computed only over the matched core atoms and unmatched
    adsorbate atoms ride along with the core's net lattice shift.
    Optional ``react_edges`` / ``prod_edges`` are precomputed MIC bonds (computed
    when ``None``); pass ``prod_edges`` only if the product bond set is unchanged.

    Returns:
        ``(positions, used_symmetry_copy)`` where the flag is true only when the
        winning candidate applied a non-identity discrete symmetry operation.
    """
    ref_pos = reactant.get_positions()
    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)

    fixed_mask = _fixed_atom_mask(reactant)
    anchor_mask = _anchor_mask(reactant, n_slab=n_slab, fixed_mask=fixed_mask)
    mobile_mask = _mobile_alignment_mask(
        anchor_mask, n_slab=n_slab, n_atoms=len(reactant)
    )
    unfixed_slab_mask = np.zeros(len(reactant), dtype=bool)
    if n_slab > 0:
        unfixed_slab_mask[: min(int(n_slab), len(reactant))] = True
        unfixed_slab_mask &= ~anchor_mask
    sym_transform_mask = mobile_mask | unfixed_slab_mask
    score_mask = _core_alignment_mask(
        n_slab=n_slab,
        n_core_mobile=n_core_mobile,
        n_atoms=len(reactant),
        mobile_mask=mobile_mask,
    )
    defer_adsorbate = (
        bool(core_only_components)
        and n_core_mobile is not None
        and int(n_core_mobile) > 0
        and np.any(mobile_mask & ~score_mask)
    )
    comp_mask = score_mask if defer_adsorbate else mobile_mask
    ads_rider_mask = (mobile_mask & ~score_mask) if defer_adsorbate else None

    prod = np.asarray(product_positions, dtype=float).copy()
    prod = _remove_anchor_origin_shift(ref_pos, prod, cell, pbc_mic, anchor_mask)
    if react_edges is None:
        react_edges = _bond_edge_set(reactant, connectivity_factor, use_mic=True)
    base_components = _mobile_intact_components(
        reactant,
        prod,
        mobile_mask=comp_mask,
        connectivity_factor=connectivity_factor,
        react_edges=react_edges,
        prod_edges=prod_edges,
    )

    def _place(pos: np.ndarray, *, recompute_prod_edges: bool = False) -> np.ndarray:
        comps = (
            _mobile_intact_components(
                reactant,
                pos,
                mobile_mask=comp_mask,
                connectivity_factor=connectivity_factor,
                react_edges=react_edges,
                prod_edges=None,
            )
            if recompute_prod_edges
            else base_components
        )
        out = _collective_mobile_lattice_snap(
            ref_pos,
            pos,
            cell,
            pbc_mic,
            comps,
            axis_a=axis_a,
            axis_b=axis_b,
            max_shift=max_lattice_shift,
            enable_cell_remap=enable_cell_remap,
            score_mask=score_mask,
            anchor_mask=anchor_mask,
        )
        if ads_rider_mask is not None and np.any(score_mask):
            core_shift = out[score_mask].mean(axis=0) - pos[score_mask].mean(axis=0)
            out[ads_rider_mask] = pos[ads_rider_mask] + core_shift
        return out

    prod = _place(prod)
    best_pos = prod.copy()
    best_used_symmetry = False

    sym_ops = (
        inplane_symmetry_operations(reactant, n_slab=n_slab)
        if allow_symmetry_copies
        else [(np.eye(3, dtype=float), np.zeros(3, dtype=float))]
    )
    use_discrete = allow_symmetry_copies and len(sym_ops) > 1
    sym_center = (
        symmetry_anchor_center(reactant, n_slab=n_slab) if use_discrete else None
    )

    if use_discrete and sym_center is not None:
        use_mic_cost = bool(enable_cell_remap and int(max_lattice_shift) >= 1)
        mob_indices = np.flatnonzero(mobile_mask)
        wrap_periodic = bool(
            use_mic_cost
            and mob_indices.size >= 3
            and _has_periodic_bonded_component(
                reactant[mob_indices],
                pbc=pbc_mic,
                connectivity_factor=connectivity_factor,
            )
        )
        has_unfixed_slab = bool(np.any(unfixed_slab_mask))

        def _sym_score(pos_cand: np.ndarray) -> tuple[float, float]:
            eval_pos = (
                consistent_product_positions(
                    reactant,
                    pos_cand,
                    n_slab=int(n_slab),
                    connectivity_factor=connectivity_factor,
                    max_lattice_shift=int(max_lattice_shift),
                    react_edges=react_edges,
                )
                if (use_mic_cost and not wrap_periodic)
                else pos_cand
            )
            return _cartesian_displacement_score(ref_pos, eval_pos, score_mask)

        best_sym_score = _sym_score(best_pos)
        for rot, tau in sym_ops:
            if (
                np.allclose(rot, np.eye(3), atol=1e-12)
                and float(np.linalg.norm(tau)) <= 1e-8
            ):
                continue
            prod_sym = apply_inplane_symmetry(
                prod,
                rot,
                center=sym_center,
                mobile_mask=sym_transform_mask,
                anchor_mask=anchor_mask,
                ref_pos=ref_pos,
                shift=tau,
            )
            if has_unfixed_slab:
                prod_sym = _rematch_surface_same_species(
                    reactant,
                    prod_sym,
                    unfixed_slab_mask,
                    cell=cell,
                    pbc_mic=pbc_mic,
                    use_mic_cost=use_mic_cost,
                    wrap_periodic_sheet=True,
                )
            prod_sym = _rematch_surface_same_species(
                reactant,
                prod_sym,
                score_mask,
                cell=cell,
                pbc_mic=pbc_mic,
                use_mic_cost=use_mic_cost,
                wrap_periodic_sheet=wrap_periodic,
            )
            if not (wrap_periodic and ads_rider_mask is None):
                prod_sym = _place(prod_sym, recompute_prod_edges=True)
            score_sym = _sym_score(prod_sym)
            if _displacement_score_improves(score_sym, best_sym_score):
                best_sym_score = score_sym
                best_pos = prod_sym
                best_used_symmetry = True

    return best_pos, best_used_symmetry


def align_product_for_neb(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    surface_cell_remap: bool = True,
    surface_max_lattice_shift: int = 1,
    n_core_mobile: int | None = None,
    allow_symmetry_copies: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    core_only_components: bool = False,
) -> tuple[np.ndarray, bool]:
    """Single NEB endpoint rigid-alignment entry point (gas Kabsch or surface PBC).

    Returns:
        ``(positions, used_symmetry_copy)``. The flag is always false for gas.
    """
    if _requires_surface_pbc_alignment(reactant, n_slab=n_slab):
        return _align_product_surface_pbc(
            reactant,
            product_positions,
            n_slab=n_slab,
            enable_cell_remap=surface_cell_remap,
            max_lattice_shift=surface_max_lattice_shift,
            n_core_mobile=n_core_mobile,
            allow_symmetry_copies=allow_symmetry_copies,
            connectivity_factor=connectivity_factor,
            react_edges=react_edges,
            prod_edges=prod_edges,
            core_only_components=core_only_components,
        )
    return (
        _align_product_kabsch_to_reactant(
            reactant,
            product_positions,
            n_slab=n_slab,
            n_core_mobile=n_core_mobile,
        ),
        False,
    )


def _align_product_kabsch_to_reactant(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
) -> np.ndarray:
    """Rigidly align product to reactant (gas-phase clusters without periodic endpoints).

    When ``n_core_mobile`` is positive and ``<= len(reactant)``, Kabsch is fit
    on ``[0:n_core_mobile]`` and applied rigidly to ALL atoms so adsorbate hops
    do not drag the frame and frozen-core ``FixAtoms`` never exclude the core
    from the rigid fit (core pinning happens downstream after Kabsch).
    """
    if n_slab > 0:
        raise SCGORuntimeError(
            "Slab NEB endpoints must use _align_product_surface_pbc, not Kabsch-only alignment."
        )
    prod = np.asarray(product_positions, dtype=float)
    n_atoms = len(reactant)
    if n_atoms == 0:
        return prod.copy()
    ref_pos = np.asarray(reactant.get_positions(), dtype=float)
    fit_stop = (
        int(n_core_mobile)
        if (n_core_mobile is not None and 0 < int(n_core_mobile) <= n_atoms)
        else n_atoms
    )
    p_ref = ref_pos[:fit_stop]
    p_prod_fit = prod[:fit_stop]
    if p_ref.shape[0] < 1:
        return prod.copy()
    center_ref = p_ref.mean(axis=0)
    center_prod = p_prod_fit.mean(axis=0)
    p_ref_c = p_ref - center_ref
    p_prod_c = p_prod_fit - center_prod
    rot = _kabsch_rotation(p_ref_c, p_prod_c) if p_ref.shape[0] >= 2 else np.eye(3)
    return (prod - center_prod) @ rot.T + center_ref


def _improper_o3_rotation(
    ref_centered: np.ndarray, mov_centered: np.ndarray
) -> np.ndarray:
    """Best improper orthogonal matrix ``Q in O(3)`` (``det Q = -1``) mapping ``mov_centered @ Q.T ≈ ref_centered``."""
    if len(ref_centered) == 0:
        return np.diag([1.0, 1.0, -1.0])
    corr = mov_centered.T @ ref_centered
    u, _s, vt = np.linalg.svd(corr)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) > 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    return rot


def _rematch_gas_core_and_kabsch(
    reactant: Atoms,
    pos_j: np.ndarray,
    nums_j: np.ndarray,
    *,
    n_core: int,
    include_fingerprint_seed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Chirality-aware (``det R in {+1, -1}``) squared-L2 Hungarian + SO(3) Kabsch fixed-point alignment."""
    n_core = max(0, int(n_core))
    pos_j = np.asarray(pos_j, dtype=float).copy()
    nums_j = np.asarray(nums_j, dtype=int).copy()
    if n_core <= 0 or n_core > len(pos_j) or n_core > len(reactant):
        return pos_j, nums_j

    ref_core = np.asarray(reactant.get_positions()[:n_core], dtype=float)
    nums_i = np.asarray(reactant.numbers[:n_core], dtype=int)
    c_ref = ref_core.mean(axis=0)
    ref_c = ref_core - c_ref

    seed_orders: list[tuple[np.ndarray, np.ndarray]] = [(pos_j.copy(), nums_j.copy())]
    if include_fingerprint_seed and n_core >= 2:
        fp_core, fp_nums = _permute_atoms_block_to_match(
            Atoms(numbers=nums_i, positions=ref_core),
            Atoms(numbers=nums_j[:n_core], positions=pos_j[:n_core]),
            mic_cell=None,
            mic_pbc=None,
        )
        if not np.allclose(fp_core, pos_j[:n_core], atol=1e-12):
            fp_pos = pos_j.copy()
            fp_all_nums = nums_j.copy()
            fp_pos[:n_core] = fp_core
            fp_all_nums[:n_core] = fp_nums
            seed_orders.append((fp_pos, fp_all_nums))

    best_pos = pos_j
    best_nums = nums_j
    best_ssd = float("inf")
    for base_p, base_n in seed_orders:
        c_prod0 = base_p[:n_core].mean(axis=0)
        prod_c0 = base_p[:n_core] - c_prod0
        rot_prop = _kabsch_rotation(ref_c, prod_c0) if n_core >= 2 else np.eye(3)
        rot_refl = (
            _improper_o3_rotation(ref_c, prod_c0)
            if n_core >= 2
            else np.diag([1.0, 1.0, -1.0])
        )
        for seed_rot in (rot_prop, rot_refl):
            # Seed permutation from either proper or reflected frame, then apply ONLY
            # proper SO(3) Kabsch rotations to original unreflected coordinates!
            seeded_core = (base_p[:n_core] - c_prod0) @ seed_rot.T + c_ref
            order, _ = _hungarian_species_order(
                ref_core, seeded_core, nums_i, base_n[:n_core], squared=True
            )
            cand_pos = base_p.copy()
            cand_nums = base_n.copy()
            cand_pos[:n_core] = base_p[:n_core][order]
            cand_nums[:n_core] = base_n[:n_core][order]
            cand_pos = _align_product_kabsch_to_reactant(
                reactant, cand_pos, n_slab=0, n_core_mobile=n_core
            )
            for _ in range(3):
                next_order, _ = _hungarian_species_order(
                    ref_core,
                    cand_pos[:n_core],
                    nums_i,
                    cand_nums[:n_core],
                    squared=True,
                )
                if np.array_equal(next_order, np.arange(n_core)):
                    break
                cand_pos[:n_core] = cand_pos[:n_core][next_order]
                cand_nums[:n_core] = cand_nums[:n_core][next_order]
                cand_pos = _align_product_kabsch_to_reactant(
                    reactant, cand_pos, n_slab=0, n_core_mobile=n_core
                )
            diff = cand_pos[:n_core] - ref_core
            ssd = float(np.sum(diff * diff))
            if ssd < best_ssd - 1e-12:
                best_ssd = ssd
                best_pos = cand_pos
                best_nums = cand_nums
    return best_pos, best_nums


def _overlay_product_core(
    atoms_i: Atoms,
    pos_j: np.ndarray,
    nums_j: np.ndarray,
    *,
    n_slab: int,
    n_core: int,
    mic_cell: np.ndarray | None,
    mic_pbc: np.ndarray | None,
    max_lattice_shift: int = 1,
    core_fp_i: np.ndarray | None = None,
    core_fp_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute product core onto reactant; Kabsch-overlay gas mobile atoms.

    Shared by TS pairing and NEB endpoint prep. Layout is
    ``[slab | core | adsorbate]``. Adsorbate atoms are not permuted. On a slab
    they take the same lattice translation as the core. Gas adsorbates ride
    the core Kabsch.

    Gas (``n_slab == 0``): fingerprint correspondence, core-derived rigid
    motion (translation if ``n_core == 1``), spatial rematch, re-Kabsch.
    Slab: spatial match in the lab frame; no 3D Kabsch.
    """
    pos_j = np.asarray(pos_j, dtype=float).copy()
    nums_j = np.asarray(nums_j, dtype=int).copy()
    n_slab = max(0, int(n_slab))
    n_core = max(0, int(n_core))
    if n_core <= 0 or n_slab + n_core > len(pos_j):
        return pos_j, nums_j
    i0, i1 = n_slab, n_slab + n_core
    core_i = Atoms(
        numbers=np.asarray(atoms_i.numbers[i0:i1], dtype=int),
        positions=np.asarray(atoms_i.get_positions()[i0:i1], dtype=float),
        cell=atoms_i.cell,
        pbc=atoms_i.pbc,
    )
    core_j = Atoms(
        numbers=nums_j[i0:i1],
        positions=pos_j[i0:i1],
        cell=atoms_i.cell,
        pbc=atoms_i.pbc,
    )
    if n_slab != 0:
        matched_core, matched_nums, shift = _permute_atoms_block_spatially(
            core_i,
            core_j,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            max_lattice_shift=max_lattice_shift,
        )
        pos_j[i0:i1] = matched_core
        nums_j[i0:i1] = matched_nums
        pos_j[i1:] += shift
        return pos_j, nums_j
    matched_core, matched_nums = _permute_atoms_block_to_match(
        core_i,
        core_j,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        fp1=core_fp_i,
        fp2=core_fp_j,
    )
    pos_j[i0:i1] = matched_core
    nums_j[i0:i1] = matched_nums
    pos_j = _align_product_kabsch_to_reactant(
        atoms_i, pos_j, n_slab=0, n_core_mobile=n_core
    )
    return _rematch_gas_core_and_kabsch(
        atoms_i,
        pos_j,
        nums_j,
        n_core=n_core,
        include_fingerprint_seed=(mic_cell is not None and mic_pbc is not None),
    )


def _pair_mic_context(
    atoms: Atoms, use_mic: bool, *, n_slab: int = 0
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return ``(cell, pbc)`` for MIC pair gates, or ``(None, None)``."""
    if use_mic and bool(np.any(atoms.pbc)):
        return _cell_array(atoms.cell), _effective_mic_pbc(atoms, n_slab=n_slab)
    return None, None


def _pair_overlay_metrics(
    atoms_i: Atoms,
    atoms_j: Atoms,
    *,
    n_slab: int,
    n_core: int,
    use_mic: bool,
    n_adsorbate: int | None = None,
    max_lattice_shift: int = 1,
    compute_ads_hop: bool = True,
    overlay_fn: Callable[..., tuple[np.ndarray, np.ndarray]] = _overlay_product_core,
    fp_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
) -> tuple[float, float]:
    """``(core_rms, ads_hop)`` from ONE shared product-core overlay."""
    n_slab = max(0, int(n_slab))
    n_core = max(0, int(n_core))
    n_atoms = len(atoms_i)
    if len(atoms_j) != n_atoms:
        return 0.0, 0.0

    if n_adsorbate is not None:
        n_ads = max(0, int(n_adsorbate))
        n_middle = n_atoms - n_slab - n_ads
        if n_middle < 0 or n_ads <= 0:
            n_ads = 0
        elif n_core == 0 and n_middle > 0:
            n_core = n_middle
    else:
        n_ads = max(0, n_atoms - n_slab - n_core)

    mic_cell, mic_pbc = _pair_mic_context(atoms_i, use_mic, n_slab=n_slab)
    pos_i = np.asarray(atoms_i.get_positions(), dtype=float)
    overlay_extra: dict[str, Any] = {}
    if (
        fp_cache is not None
        and overlay_fn is _overlay_product_core
        and n_slab == 0
        and n_core > 0
        and n_core <= n_atoms
    ):
        for tag_key, src_atoms in (("core_fp_i", atoms_i), ("core_fp_j", atoms_j)):
            ck = (id(src_atoms), 0, n_core)
            cached_fp = fp_cache.get(ck)
            if cached_fp is None:
                cached_fp = _local_distance_fingerprints(
                    src_atoms[:n_core], cell=mic_cell, pbc=mic_pbc
                )
                fp_cache[ck] = cached_fp
            overlay_extra[tag_key] = cached_fp

    pos_j, nums_j = overlay_fn(
        atoms_i,
        np.asarray(atoms_j.get_positions(), dtype=float),
        np.asarray(atoms_j.numbers, dtype=int),
        n_slab=n_slab,
        n_core=n_core,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=max_lattice_shift,
        **overlay_extra,
    )

    def _mic_norms(dlt: np.ndarray) -> np.ndarray:
        if mic_cell is not None and mic_pbc is not None:
            dlt, _ = find_mic_fast(dlt, mic_cell, mic_pbc)
        return np.linalg.norm(dlt, axis=1)

    core_rms = 0.0
    if n_core > 0:
        i0, i1 = n_slab, n_slab + n_core
        dlt = pos_j[i0:i1] - pos_i[i0:i1]
        norms = _mic_norms(dlt)
        core_rms = float(np.sqrt(np.mean(norms * norms)))

    ads_hop = 0.0
    if compute_ads_hop and n_ads > 0:
        a0, a1 = n_slab + n_core, n_slab + n_core + n_ads
        ads_i = Atoms(
            numbers=np.asarray(atoms_i.numbers[a0:a1], dtype=int),
            positions=pos_i[a0:a1],
            cell=atoms_i.cell,
            pbc=atoms_i.pbc,
        )
        ads_j = Atoms(
            numbers=nums_j[a0:a1],
            positions=pos_j[a0:a1],
            cell=atoms_i.cell,
            pbc=atoms_i.pbc,
        )
        ads_fp_i: np.ndarray | None = None
        if fp_cache is not None:
            ak = (id(atoms_i), a0, a1)
            ads_fp_i = fp_cache.get(ak)
            if ads_fp_i is None:
                ads_fp_i = _local_distance_fingerprints(
                    ads_i, cell=mic_cell, pbc=mic_pbc
                )
                fp_cache[ak] = ads_fp_i
        matched_ads, _matched_ads_nums = _permute_atoms_block_to_match(
            ads_i,
            ads_j,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            fp1=ads_fp_i,
        )
        hop = _mic_norms(matched_ads - pos_i[a0:a1])
        ads_hop = float(np.max(hop))

    return core_rms, ads_hop


def align_and_polish_frozen_core_pair(
    react_ep: Atoms,
    prod_ep: Atoms,
    neb_cfg: NebRunConfig,
    *,
    relaxer: Any | None = None,
    calculator: Calculator | None = None,
) -> tuple[Atoms, Atoms]:
    """Pin ``prod_ep``'s core onto ``react_ep``'s core under ``freeze_core_geometry``.

    When ``prod_ep`` came from a frozen-core GO database (``core_rms <= 1e-4 Å``),
    this snaps ``[n_slab : n_slab + n_core]`` to exact bit-identity with zero
    force evaluations. When ``prod_ep`` came from a flexible-core database
    (``core_rms > 1e-4 Å``), it snaps the core and runs a short constrained
    adsorbate polish (up to 80 FIRE steps with ``[fixed_slab | core]`` frozen) so
    the product endpoint is stationary on the frozen-core PES and carries an
    updated ``scgo_frozen_core_product_energy`` reference energy.
    """
    if not (
        neb_cfg.freeze_core_geometry
        and neb_cfg.n_core_mobile is not None
        and int(neb_cfg.n_core_mobile) > 0
    ):
        return react_ep, prod_ep
    n_slab_i = max(0, int(neb_cfg.n_slab))
    n_core_i = int(neb_cfg.n_core_mobile)
    if len(prod_ep) != len(react_ep) or n_slab_i + n_core_i > len(react_ep):
        return react_ep, prod_ep

    i0, i1 = n_slab_i, n_slab_i + n_core_i
    mic_cell, mic_pbc = _mic_matching_context(react_ep, n_slab=n_slab_i)
    pos_j, nums_j = _overlay_product_core(
        react_ep,
        np.asarray(prod_ep.get_positions(), dtype=float),
        np.asarray(prod_ep.numbers, dtype=int),
        n_slab=n_slab_i,
        n_core=n_core_i,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=int(neb_cfg.neb_surface_max_lattice_shift),
    )
    ref_pos = np.asarray(react_ep.get_positions(), dtype=float)
    dlt = pos_j[i0:i1] - ref_pos[i0:i1]
    if mic_cell is not None and mic_pbc is not None:
        dlt, _ = find_mic_fast(dlt, mic_cell, mic_pbc)
    core_rms = float(np.sqrt(np.mean(np.sum(dlt * dlt, axis=1))))

    fixed_slab = (
        _fixed_atom_mask(react_ep)[:n_slab_i]
        if n_slab_i > 0
        else np.zeros(0, dtype=bool)
    )

    def _pin_frozen(target: Atoms, src_pos: np.ndarray) -> None:
        pinned = np.asarray(src_pos, dtype=float).copy()
        pinned[i0:i1] = ref_pos[i0:i1]
        if n_slab_i > 0 and np.any(fixed_slab):
            pinned[:n_slab_i][fixed_slab] = ref_pos[:n_slab_i][fixed_slab]
        target.set_positions(pinned, apply_constraint=False)

    _pin_frozen(prod_ep, pos_j)
    prod_ep.numbers = nums_j
    attach_core_fixatoms(react_ep, n_slab=n_slab_i, n_core=n_core_i)
    attach_core_fixatoms(prod_ep, n_slab=n_slab_i, n_core=n_core_i)

    if core_rms <= 1e-4:
        return react_ep, prod_ep

    if relaxer is not None:
        _clear_cached_energy_tags(prod_ep)
        [(ep_energy, ep_relaxed)] = relaxer.relax_batch(
            [prod_ep], steps=_FROZEN_CORE_POLISH_STEPS
        )
        if not math.isfinite(float(ep_energy)):
            raise SCGOValidationError(
                f"Frozen-core product relaxation produced non-finite energy ({ep_energy})"
            )
        _pin_frozen(prod_ep, ep_relaxed.get_positions())
        attach_singlepoint_from_relax_output(
            prod_ep, ep_energy, ep_relaxed, require_forces=False
        )
        prod_ep.info["scgo_frozen_core_product_energy"] = float(ep_energy)
    elif calculator is not None:
        _clear_cached_energy_tags(prod_ep)
        ep_energy = float(
            perform_local_relaxation(
                prod_ep,
                calculator,
                FIRE,
                fmax=float(neb_cfg.neb_fmax),
                steps=_FROZEN_CORE_POLISH_STEPS,
                center_after_relax=False,
                preserve_frame=True,
            )
        )
        if not math.isfinite(ep_energy):
            raise SCGOValidationError(
                f"Frozen-core product relaxation produced non-finite energy ({ep_energy})"
            )
        _pin_frozen(prod_ep, prod_ep.get_positions())
        prod_ep.info["scgo_frozen_core_product_energy"] = ep_energy
        prod_ep.calc = calculator

    return react_ep, prod_ep


def _reorder_product_to_match_reactant(
    reactant: Atoms,
    product: Atoms,
    *,
    n_slab: int,
    max_lattice_shift: int = 1,
) -> np.ndarray:
    """Reorder non-blockwise product atoms (positions and species) to match reactant."""
    n_atom = len(reactant)
    mic_cell, mic_pbc = _mic_matching_context(reactant, n_slab=n_slab)
    if 0 < n_slab < n_atom:
        # Lab-frame spatial matching: rotation-invariant fingerprints scramble
        # atom identities across equivalent slab sites and rigid/PBC alignment
        # cannot undo it.
        p_m, n_m = _permute_atoms_block_to_match(
            reactant[n_slab:],
            product[n_slab:],
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
        )
        pos = product.get_positions().copy()
        nums = product.numbers.copy()
        pos[n_slab:] = p_m
        nums[n_slab:] = n_m
        product.set_positions(pos, apply_constraint=False)
        product.numbers = nums
        return pos
    mapping = _match_atoms_by_fingerprint(
        reactant, product, mic_cell=mic_cell, mic_pbc=mic_pbc
    )
    product.set_positions(product.get_positions()[mapping], apply_constraint=False)
    product.numbers = product.numbers[mapping]
    return product.get_positions()


def _kabsch_row_rotation(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return ``R`` such that centered row-vectors satisfy ``src @ R ≈ dst``.

    :func:`kabsch_rotation` satisfies ``moving @ R.T ≈ reference``. Callers
    here right-multiply, so the row-vector map is that matrix transposed.
    """
    src_a = np.asarray(src, dtype=float)
    dst_a = np.asarray(dst, dtype=float)
    return _kabsch_rotation(dst_a, src_a).T


def _anchor_centered_points_are_collinear(
    centered: np.ndarray, *, tol: float = 1e-8
) -> bool:
    """True when all rows of ``centered`` lie on one line through the origin."""
    pts = np.asarray(centered, dtype=float)
    if len(pts) < 3:
        return True
    norms = np.linalg.norm(pts, axis=1)
    nonzero = pts[norms > tol]
    if len(nonzero) < 2:
        return True
    direction = nonzero[0] / float(np.linalg.norm(nonzero[0]))
    for row in nonzero[1:]:
        cross = np.cross(direction, row)
        if float(np.linalg.norm(cross)) > tol * max(float(np.linalg.norm(row)), 1.0):
            return False
    return True


def _fragment_endpoint_distances_agree(
    reactant: Atoms,
    product: Atoms,
    members: Sequence[int],
    *,
    tol: float,
    mic: bool,
) -> bool:
    """True when every pairwise distance inside ``members`` agrees within ``tol``."""
    idx = [int(i) for i in members]
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            d_r = float(reactant.get_distance(idx[i], idx[j], mic=mic))
            d_p = float(product.get_distance(idx[i], idx[j], mic=mic))
            if abs(d_r - d_p) > tol:
                return False
    return True


def _min_distance_to_support(
    point: np.ndarray,
    support: np.ndarray,
    *,
    cell: np.ndarray | None,
    pbc: np.ndarray | list[bool] | None,
    mic: bool,
) -> float:
    """Nearest distance from ``point`` to any row of ``support``."""
    if len(support) == 0:
        return float("inf")
    dlt = np.asarray(support, dtype=float) - np.asarray(point, dtype=float).reshape(
        1, 3
    )
    if mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        dlt, _ = find_mic_fast(dlt, cell, pbc)
    return float(np.linalg.norm(dlt, axis=1).min())


def _select_fragment_anchor(
    reactant: Atoms,
    product: Atoms,
    members: Sequence[int],
    support_indices: Sequence[int],
    *,
    mic: bool,
) -> int:
    """Fragment atom bound to the support at both endpoints.

    Picks ``argmin_i max(d_reactant(i), d_product(i))`` so a binding-atom flip
    cannot choose an atom that is only mediocre at each end.
    """
    idx = [int(i) for i in members]
    if len(idx) == 1:
        return idx[0]
    support = [int(i) for i in support_indices]
    if not support:
        return idx[0]
    r_pos = reactant.get_positions()
    p_pos = product.get_positions()
    r_sup = r_pos[support]
    p_sup = p_pos[support]
    cell = _cell_array(reactant.cell) if mic else None
    pbc = _pbc_for_mic_alignment(reactant.pbc) if mic else None
    best_i = idx[0]
    best_score = float("inf")
    for atom_i in idx:
        d_r = _min_distance_to_support(
            r_pos[atom_i], r_sup, cell=cell, pbc=pbc, mic=mic
        )
        d_p = _min_distance_to_support(
            p_pos[atom_i], p_sup, cell=cell, pbc=pbc, mic=mic
        )
        score = max(d_r, d_p)
        if score < best_score - 1e-12 or (
            abs(score - best_score) <= 1e-12 and atom_i < best_i
        ):
            best_score = score
            best_i = atom_i
    return best_i


def _fragment_pose_rotation(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    anchor_row: int,
) -> np.ndarray:
    """Rotation about the anchor taking reactant fragment coords onto the product."""
    src_c = np.asarray(src, dtype=float) - np.asarray(src[anchor_row], dtype=float)
    dst_c = np.asarray(dst, dtype=float) - np.asarray(dst[anchor_row], dtype=float)
    if _anchor_centered_points_are_collinear(
        src_c
    ) or _anchor_centered_points_are_collinear(dst_c):
        # Principal direction: farthest atom from the anchor (dimers: the other atom).
        norms = np.linalg.norm(src_c, axis=1)
        norms[anchor_row] = -1.0
        far = int(np.argmax(norms))
        return rotation_matrix_a_to_b(src_c[far], dst_c[far]).T
    return _kabsch_row_rotation(src_c, dst_c)


def _unwrap_fragment_about_row(
    pts: np.ndarray,
    ref_row: int,
    atoms: Atoms,
) -> np.ndarray:
    """Unwrap a fragment's internal vectors about ``ref_row`` under PBC when active."""
    arr = np.asarray(pts, dtype=float)
    if len(arr) <= 1 or not atoms_has_periodic_cell(atoms):
        return arr
    cell = _cell_array(atoms.cell)
    if ref_row == 0:
        return unwrap_fragment_positions(arr, cell, atoms.pbc, use_mic=True)
    swapped = arr.copy()
    swapped[[0, ref_row]] = swapped[[ref_row, 0]]
    unwrapped = unwrap_fragment_positions(swapped, cell, atoms.pbc, use_mic=True)
    unwrapped[[0, ref_row]] = unwrapped[[ref_row, 0]]
    return unwrapped


def _place_rigid_fragment_about_anchor(
    images: list[Atoms],
    members: Sequence[int],
    anchor: int,
    *,
    reactant: np.ndarray,
    product: np.ndarray,
) -> None:
    """Rebuild interior images from a rigid pose about ``anchor`` (IDPP path)."""
    idx = np.asarray([int(i) for i in members], dtype=int)
    anchor_i = int(anchor)
    local = {int(g): li for li, g in enumerate(idx.tolist())}
    if anchor_i not in local:
        raise SCGOValidationError("anchor must be a member of the fragment")
    anchor_row = local[anchor_i]
    src = _unwrap_fragment_about_row(reactant[idx], anchor_row, images[0])
    dst = _unwrap_fragment_about_row(product[idx], anchor_row, images[-1])
    rot = _fragment_pose_rotation(src, dst, anchor_row=anchor_row)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3), rot])))
    src_rel = src - src[anchor_row]
    n_img = len(images)
    for k in range(1, n_img - 1):
        t = k / (n_img - 1)
        rot_t = slerp([t]).as_matrix()[0]
        pos = images[k].get_positions()
        anchor_t = pos[anchor_i]
        pos[idx] = anchor_t + src_rel @ rot_t
        images[k].set_positions(pos, apply_constraint=False)


def _adsorbate_fragment_slices(
    *,
    n_slab: int,
    n_core: int,
    fragment_lengths: Sequence[int],
) -> list[list[int]]:
    """Global atom indices for each adsorbate fragment block."""
    cursor = int(n_slab) + int(n_core)
    slices: list[list[int]] = []
    for frag_len in fragment_lengths:
        n = int(frag_len)
        slices.append(list(range(cursor, cursor + n)))
        cursor += n
    return slices


def _support_indices_for_anchor(
    *,
    n_slab: int,
    n_core: int,
) -> list[int]:
    """Cluster block when present; otherwise the slab (surface-adsorbate)."""
    n_slab_i = int(n_slab)
    n_core_i = int(n_core)
    if n_core_i > 0:
        return list(range(n_slab_i, n_slab_i + n_core_i))
    if n_slab_i > 0:
        return list(range(n_slab_i))
    return []


def resolve_min_neb_endpoint_displacement(
    symbols: Sequence[str] | None = None,
) -> float:
    """Minimum mobile endpoint travel (Å) separating distinct minima (~0.11 * d_cov)."""
    if not symbols:
        return MIN_NEB_ENDPOINT_DISPLACEMENT_A
    d_cov = mean_covalent_bond_length(list(symbols))
    return float(np.clip(0.11 * d_cov, 0.15, 0.35))


def resolve_neb_band_params(
    reactant: Atoms | None = None,
    product: Atoms | None = None,
    *,
    neb_n_images: int | str | None = "auto",
    neb_spring_constant: float | str | None = "auto",
    neb_steps: int | str | None = "auto",
    system_type: SystemType | None = None,
    n_slab: int = 0,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    mobile_symbols: Sequence[str] | None = None,
    mic: bool = False,
) -> tuple[int, float, int]:
    """Resolve ``(n_images, spring_constant, neb_steps)`` from path arc-length & covalent radii."""
    has_ads = bool(
        system_type is not None and get_system_policy(system_type).has_adsorbate
    )
    uses_surf = bool(
        system_type is not None and get_system_policy(system_type).uses_surface
    )
    n_slab_i = max(0, int(n_slab))
    if mobile_symbols is not None:
        syms = list(mobile_symbols)
    elif reactant is not None and len(reactant) > n_slab_i:
        syms = list(reactant.get_chemical_symbols()[n_slab_i:])
    elif reactant is not None:
        syms = list(reactant.get_chemical_symbols())
    else:
        syms = []
    d_cov = mean_covalent_bond_length(syms)

    # Compute path arc length Delta S, max travel d_max, and participation N_eff when endpoints exist.
    delta_s = 0.0
    d_max = 0.0
    n_eff = 1.0
    if reactant is not None and product is not None and len(reactant) == len(product):
        dlt = np.asarray(product.get_positions()[n_slab_i:], dtype=float) - np.asarray(
            reactant.get_positions()[n_slab_i:], dtype=float
        )
        if dlt.size > 0:
            if mic and bool(np.any(reactant.pbc)):
                dlt_mic, _ = find_mic_fast(
                    dlt,
                    _cell_array(reactant.cell),
                    _pbc_for_mic_alignment(reactant.pbc),
                )
                dlt = np.asarray(dlt_mic, dtype=float)
            d2 = np.sum(dlt * dlt, axis=1)
            sum_d2 = float(np.sum(d2))
            if sum_d2 > 1e-12:
                delta_s = float(np.sqrt(sum_d2))
                d_max = float(np.sqrt(np.max(d2)))
                sum_d4 = float(np.sum(d2 * d2))
                n_eff = float((sum_d2 * sum_d2) / max(sum_d4, 1e-18))

    if neb_n_images is None or is_auto_sentinel(neb_n_images):
        floor_imgs = 7 if has_ads else 5
        if d_max <= 1e-8:
            resolved_imgs = floor_imgs
        else:
            eff_travel = max(d_max, delta_s / max(1.0, float(np.sqrt(n_eff))))
            # Elementary hops span ~2.0-2.8 Å even for light adsorbates (OH/H on slab);
            # M interior images divide eff_travel into (M + 1) segments.
            target_spacing = 0.40 * max(d_cov, 2.0)
            raw_imgs = int(np.ceil(eff_travel / target_spacing)) - 1
            resolved_imgs = int(np.clip(raw_imgs, floor_imgs, 11))
    else:
        resolved_imgs = int(neb_n_images)

    if neb_spring_constant is None or is_auto_sentinel(neb_spring_constant):
        # Bare paths keep gentle tangent springs (~0.10 eV/A^2); adsorbate paths
        # require stiffer tangent spacing (~0.45-0.55 eV/A^2) so images do not
        # slide down shallow rotational/diffusion wells into endpoints.
        if has_ads:
            base_k = 2.60 / (max(2.1, d_cov) ** 2)
            resolved_k = float(np.clip(base_k, 0.42, 0.56))
        else:
            base_k = 0.58 / (max(2.2, d_cov) ** 2)
            resolved_k = float(np.clip(base_k, 0.08, 0.15))
    else:
        resolved_k = float(neb_spring_constant)

    if neb_steps is None or is_auto_sentinel(neb_steps):
        base_steps = auto_niter_ts(syms)
        img_scale = max(1.0, float(resolved_imgs + 1) / 6.0)
        fmax_scale = float(
            np.clip((DEFAULT_FMAX_THRESHOLD / max(1e-3, float(fmax))) ** 0.5, 0.6, 3.0)
        )
        regime_mult = 2.2 if has_ads else (1.5 if uses_surf else 1.0)
        regime_floor = 2500 if has_ads else (1400 if uses_surf else 800)
        resolved_steps = max(
            regime_floor, round(base_steps * img_scale * fmax_scale * regime_mult)
        )
    else:
        resolved_steps = int(neb_steps)

    return resolved_imgs, resolved_k, resolved_steps


def _agreed_fixbondlengths_pairs(
    reactant: Atoms,
    product: Atoms,
    *,
    tol: float,
    mic: bool,
) -> list[tuple[int, int]]:
    """Return ``(i, j)`` ``FixBondLengths`` pairs whose endpoint lengths agree within ``tol``."""
    pairs: list[tuple[int, int]] = []
    for constraint in reactant.constraints:
        if not isinstance(constraint, FixBondLengths):
            continue
        for a, b in constraint.pairs:
            i, j = int(a), int(b)
            d_r = float(reactant.get_distance(i, j, mic=mic))
            d_p = float(product.get_distance(i, j, mic=mic))
            if abs(d_r - d_p) <= tol:
                pairs.append((i, j))
    return pairs


def _interpolate_band_subset(
    images: list[Atoms],
    subset_indices: Sequence[int],
    *,
    method: str,
    mic: bool,
    linear_mic: bool | None = None,
    fixed_global_indices: set[int] | None = None,
    agreed_bond_pairs: Sequence[tuple[int, int]] = (),
) -> None:
    """Run continuous-seed linear + periodic-constrained IDPP on an atom subset."""
    idx = np.asarray(sorted({int(i) for i in subset_indices}), dtype=int)
    if len(idx) == 0 or len(images) < 3:
        return
    n_interior = len(images) - 2
    react = images[0]
    prod = images[-1]
    r_pos = react.get_positions()[idx].copy()
    p_pos = prod.get_positions()[idx].copy()
    g_to_loc = {int(g_i): loc_i for loc_i, g_i in enumerate(idx.tolist())}
    fixed_sub = (
        [
            loc_i
            for loc_i, g_i in enumerate(idx.tolist())
            if int(g_i) in fixed_global_indices
        ]
        if fixed_global_indices
        else []
    )
    if fixed_sub:
        p_pos[fixed_sub] = r_pos[fixed_sub]
        if len(fixed_sub) >= len(idx):
            for full in images:
                pos = full.get_positions()
                pos[idx] = r_pos
                full.set_positions(pos, apply_constraint=False)
            return

    sub_bonds = [
        (g_to_loc[a], g_to_loc[b])
        for a, b in agreed_bond_pairs
        if a in g_to_loc
        and b in g_to_loc
        and not (g_to_loc[a] in fixed_sub and g_to_loc[b] in fixed_sub)
    ]

    sub0 = Atoms(
        numbers=react.numbers[idx],
        positions=r_pos,
        cell=react.cell,
        pbc=react.pbc,
    )
    sub1 = Atoms(
        numbers=prod.numbers[idx],
        positions=p_pos,
        cell=prod.cell,
        pbc=prod.pbc,
    )
    sub_images = [sub0] + [sub0.copy() for _ in range(n_interior)] + [sub1]
    neb_seed = NEB(sub_images, method=DEFAULT_NEB_TANGENT_METHOD)
    seed_mic = mic if linear_mic is None else bool(linear_mic)
    neb_seed.interpolate(method="linear", mic=seed_mic, apply_constraint=False)

    # Seed agreed rigid bond components smoothly so rotating fragments never
    # collapse along the linear chord before constrained IDPP runs.
    if sub_bonds:
        _restore_agreed_fixbondlengths_on_subset(
            neb_seed.images,
            sub_bonds,
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            mic=mic,
            com_mic=seed_mic,
        )

    if method == "idpp":
        sub_constraints: list[Any] = []
        if fixed_sub:
            sub_constraints.append(FixAtoms(indices=fixed_sub))
        if sub_bonds:
            sub_constraints.append(FixBondLengths(sub_bonds))
        if sub_constraints:
            for sub_img in neb_seed.images:
                sub_img.set_constraint([copy(c) for c in sub_constraints])
        idpp_interpolate(images=neb_seed, traj=None, log=None, mic=mic)

    for full, sub in zip(images, neb_seed.images, strict=True):
        pos = full.get_positions()
        sub_pos = sub.get_positions()
        if fixed_sub:
            sub_pos = sub_pos.copy()
            sub_pos[fixed_sub] = r_pos[fixed_sub]
        pos[idx] = sub_pos
        full.set_positions(pos, apply_constraint=False)


def _slerp_rigid_fragment_about_com(
    images: list[Atoms],
    member_indices: np.ndarray,
    *,
    reactant_pos: np.ndarray,
    product_pos: np.ndarray,
    mic: bool = False,
) -> None:
    """Interpolate a rigid fragment across interior ``images`` via Kabsch + COM Slerp."""
    src = _unwrap_fragment_about_row(reactant_pos[member_indices], 0, images[0])
    dst = _unwrap_fragment_about_row(product_pos[member_indices], 0, images[-1])
    com_r = src.mean(axis=0)
    com_p = dst.mean(axis=0)
    src_rel = src - com_r
    rot = _kabsch_row_rotation(src_rel, dst - com_p)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3), rot])))
    d_com = com_p - com_r
    if mic and atoms_has_periodic_cell(images[0]):
        d_com_mic, _ = find_mic_fast(
            d_com.reshape(1, 3),
            _cell_array(images[0].cell),
            np.asarray(images[0].pbc, dtype=bool),
        )
        d_com = np.asarray(d_com_mic, dtype=float).reshape(3)
    n_img = len(images)
    for k in range(1, n_img - 1):
        t = k / (n_img - 1)
        rot_t = slerp([t]).as_matrix()[0]
        com_t = com_r + t * d_com
        pos = images[k].get_positions()
        pos[member_indices] = com_t + src_rel @ rot_t
        images[k].set_positions(pos, apply_constraint=False)


def _restore_agreed_fixbondlengths_on_subset(
    sub_images: list[Atoms],
    sub_bonds: Sequence[tuple[int, int]],
    *,
    tol: float,
    mic: bool,
    com_mic: bool | None = None,
) -> None:
    """Seed rigid-pose rotation on ``sub_images`` for agreed ``FixBondLengths`` components."""
    if len(sub_images) < 3 or not sub_bonds:
        return
    r_at = sub_images[0]
    p_at = sub_images[-1]
    r_pos = r_at.get_positions()
    p_pos = p_at.get_positions()
    edges = [
        (int(a), int(b))
        for a, b in sub_bonds
        if abs(
            float(r_at.get_distance(int(a), int(b), mic=mic))
            - float(p_at.get_distance(int(a), int(b), mic=mic))
        )
        <= tol
    ]
    if not edges:
        return
    eff_com_mic = mic if com_mic is None else bool(com_mic)
    groups = union_find_components_from_edges(edges)
    for members in groups.values():
        if len(members) < 2:
            continue
        m_idx = np.asarray(sorted(members), dtype=int)
        _slerp_rigid_fragment_about_com(
            sub_images,
            m_idx,
            reactant_pos=r_pos,
            product_pos=p_pos,
            mic=eff_com_mic,
        )


def _minimally_rigid_scaffold_edges(
    members: Sequence[int], positions: np.ndarray
) -> list[tuple[int, int]]:
    """Return a minimally rigid 3D trilateration edge set (3n-6 edges for n >= 4)."""
    idx = [int(m) for m in members]
    n = len(idx)
    if n <= 4:
        return [(idx[a], idx[b]) for a in range(n) for b in range(a + 1, n)]
    pts = np.asarray(positions, dtype=float)[idx]
    a1 = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1))) or 1
    v01 = pts[a1] - pts[0]
    areas = np.linalg.norm(np.cross(pts - pts[0], v01), axis=1)
    areas[[0, a1]] = -1.0
    a2 = int(np.argmax(areas))
    vols = np.abs((pts - pts[0]) @ np.cross(v01, pts[a2] - pts[0]))
    vols[[0, a1, a2]] = -1.0
    core_local = (0, a1, a2, int(np.argmax(vols)))
    core = [idx[k] for k in core_local]
    edges = [(core[i], core[j]) for i in range(4) for j in range(i + 1, 4)]
    core_set = set(core_local)
    edges.extend(
        (anc, g_i)
        for loc_i, g_i in enumerate(idx)
        if loc_i not in core_set
        for anc in core[:3]
    )
    return edges


def _apply_rigid_adsorbate_pose_interpolation(
    images: list[Atoms],
    *,
    method: str,
    mic: bool,
    linear_mic: bool | None = None,
    n_slab: int,
    n_core: int,
    fragment_lengths: Sequence[int],
    tol: float,
    fixed_global_indices: set[int] | None = None,
    agreed_bond_pairs: Sequence[tuple[int, int]] = (),
) -> set[int]:
    """Seed rigid adsorbate poses about binding anchors, then refine jointly via constrained IDPP."""
    if len(images) < 3:
        return set()
    reactant = images[0]
    product = images[-1]
    r_pos = reactant.get_positions()
    p_pos = product.get_positions()
    support = _support_indices_for_anchor(n_slab=n_slab, n_core=n_core)
    ads_start = int(n_slab) + int(n_core)
    idpp_indices: list[int] = list(range(ads_start))
    posed_atoms: set[int] = set()
    rigid_specs: list[tuple[list[int], int]] = []

    for members in _adsorbate_fragment_slices(
        n_slab=n_slab, n_core=n_core, fragment_lengths=fragment_lengths
    ):
        if len(members) == 1:
            idpp_indices.append(members[0])
            continue
        if not _fragment_endpoint_distances_agree(
            reactant, product, members, tol=tol, mic=mic
        ):
            idpp_indices.extend(members)
            continue
        anchor = _select_fragment_anchor(reactant, product, members, support, mic=mic)
        idpp_indices.append(anchor)
        rigid_specs.append((members, anchor))
        posed_atoms.update(members)

    # First interpolate support + anchors to obtain smooth anchor trajectories.
    _interpolate_band_subset(
        images,
        idpp_indices,
        method=method,
        mic=mic,
        linear_mic=linear_mic,
        fixed_global_indices=fixed_global_indices,
        agreed_bond_pairs=agreed_bond_pairs,
    )
    for members, anchor in rigid_specs:
        _place_rigid_fragment_about_anchor(
            images,
            members,
            anchor,
            reactant=r_pos,
            product=p_pos,
        )
    # When IDPP is requested, refine the full band under holonomic rigid-fragment
    # bond constraints + FixAtoms so rotated fragments steer clear of support atoms
    # instead of colliding along a blind post-hoc Euclidean Slerp.
    if method == "idpp" and rigid_specs:
        rigid_edges: list[tuple[int, int]] = list(agreed_bond_pairs)
        for members, _anchor in rigid_specs:
            rigid_edges.extend(_minimally_rigid_scaffold_edges(members, r_pos))
        rigid_edges = sorted({(min(a, b), max(a, b)) for a, b in rigid_edges if a != b})
        fixed_set = set(fixed_global_indices or ())
        work_imgs = [img.copy() for img in images]
        work_cons: list[Any] = []
        if fixed_set:
            work_cons.append(FixAtoms(indices=sorted(fixed_set)))
        if rigid_edges:
            work_cons.append(FixBondLengths(rigid_edges))
        for w_img in work_imgs:
            w_img.set_constraint([copy(c) for c in work_cons])
        neb_refine = _ConstrainedNEB(work_imgs, method=DEFAULT_NEB_TANGENT_METHOD)
        idpp_interpolate(
            images=neb_refine,
            traj=None,
            log=None,
            mic=mic,
            fmax=0.1,
            steps=60,
        )
        for k in range(1, len(images) - 1):
            new_p = neb_refine.images[k].get_positions()
            if fixed_set:
                new_p = new_p.copy()
                fix_arr = np.asarray(sorted(fixed_set), dtype=int)
                new_p[fix_arr] = r_pos[fix_arr]
            images[k].set_positions(new_p, apply_constraint=False)
    return posed_atoms


def _restore_agreed_fixbondlengths(
    images: list[Atoms],
    *,
    tol: float,
    mic: bool,
    com_mic: bool | None = None,
    exclude_atoms: set[int] | None = None,
    n_slab: int = 0,
    n_core: int = 0,
) -> None:
    """Rigidly carry frozen fragments between endpoints.

    Interpolation runs with ``apply_constraint=False`` so slab ``FixAtoms`` can
    follow the path. Cartesian IDPP then shortens a rotating ``FixBondLengths``
    fragment along the chord, and that clash keeps NEB off ``fmax`` or leaves a
    spurious multi-eV barrier. Each connected component whose endpoint distances
    already agree within ``tol`` is replaced by a rigid slerp.

    When a support block exists (``n_slab`` or ``n_core``), the fragment is
    rebuilt about a binding-site anchor so the path tracks the metal rather
    than cutting through it on a center-of-mass chord. Without a support, the
    fragment center travels on the straight line between the endpoints.

    Components that intersect ``exclude_atoms`` (rigid adsorbate poses already
    placed about an IDPP anchor) are skipped so a second restore cannot undo
    the anchored pose.
    """
    if len(images) < 3:
        return
    bond_constraints = [
        c for c in images[0].constraints if isinstance(c, FixBondLengths)
    ]
    if not bond_constraints:
        return
    reactant_atoms = images[0]
    product_atoms = images[-1]
    reactant = reactant_atoms.get_positions()
    product = product_atoms.get_positions()
    skip = exclude_atoms or set()
    edges: list[tuple[int, int]] = []
    for constraint in bond_constraints:
        for a, b in constraint.pairs:
            i, j = int(a), int(b)
            if i in skip or j in skip:
                continue
            d_r = float(reactant_atoms.get_distance(i, j, mic=mic))
            d_p = float(product_atoms.get_distance(i, j, mic=mic))
            if abs(d_r - d_p) <= tol:
                edges.append((i, j))
    groups = union_find_components_from_edges(edges)
    components = [sorted(members) for members in groups.values() if len(members) >= 2]
    if not components:
        return

    support = _support_indices_for_anchor(n_slab=n_slab, n_core=n_core)
    for members in components:
        if any(m in skip for m in members):
            continue
        idx = np.asarray(members, dtype=int)
        if support:
            anchor = _select_fragment_anchor(
                reactant_atoms, product_atoms, members, support, mic=mic
            )
            _place_rigid_fragment_about_anchor(
                images,
                members,
                anchor,
                reactant=reactant,
                product=product,
            )
            continue
        _slerp_rigid_fragment_about_com(
            images,
            idx,
            reactant_pos=reactant,
            product_pos=product,
            mic=(mic if com_mic is None else bool(com_mic)),
        )


def _warn_if_interpolated_bonds_stretch(
    images: list[Atoms],
    *,
    tol: float,
    mic: bool,
    verbosity: int = 1,
) -> None:
    """Diagnostic: warn if interior images stretch any ``FixBondLengths`` pair.

    Compares each interpolated interior image's ``FixBondLengths`` pair distance
    against the endpoint pair distance (the larger of the two endpoints is the
    reference). This is a diagnostic only: it never raises, so a pathological
    IDPP interpolation does not abort a normal TS run.
    """
    if len(images) < 3:
        return
    bond_constraints = [
        c for c in images[0].constraints if isinstance(c, FixBondLengths)
    ]
    if not bond_constraints:
        return
    reactant = images[0]
    product = images[-1]
    for constraint in bond_constraints:
        for a, b in constraint.pairs:
            d_r = float(reactant.get_distance(int(a), int(b), mic=mic))
            d_p = float(product.get_distance(int(a), int(b), mic=mic))
            ref = max(d_r, d_p)
            for img in images[1:-1]:
                d = float(img.get_distance(int(a), int(b), mic=mic))
                if abs(d - ref) > tol:
                    log_warning_v(
                        logger,
                        "Post-interpolation FixBondLengths pair (%d, %d) stretched to "
                        "%.3f A (endpoint %.3f A, tol %.3f A) in an interior NEB image",
                        int(a),
                        int(b),
                        d,
                        ref,
                        tol,
                        verbosity=verbosity,
                    )
                    break  # one warning per violated pair is enough


def interpolate_path(
    atoms1: Atoms,
    atoms2: Atoms,
    n_images: int | str = 5,
    method: str = "idpp",
    mic: bool = False,
    *,
    align_endpoints: bool = True,
    perturb_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    system_type: SystemType | None = None,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    neb_surface_cell_remap: bool = True,
    neb_surface_max_lattice_shift: int = 1,
    neb_interpolation_bond_tolerance_a: float | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_symmetry_copies: bool = True,
    freeze_core_geometry: bool = False,
    verbosity: int = 1,
) -> list[Atoms]:
    """Interpolate between two structures and return images including endpoints.

    ``align_endpoints`` (default True): reorder endpoint atoms to match reactant.
    For slab/surface workflows (``n_slab > 0`` or exactly two periodic axes),
    alignment uses ``_align_product_surface_pbc``: one shared Cartesian lattice
    image per bonded mobile component (lone adatoms stay on per-atom MIC),
    optional integer in-plane shifts up to ``neb_surface_max_lattice_shift``,
    discrete slab-validated proper rotations when available, and global
    in-plane Kabsch when enabled (scored alongside discrete ops), with anchors
    reset to the reactant slab frame. Intact mobile fragments are then
    unwrapped along minimum-image reactant bonds so ASE MIC interpolation
    cannot split them.
    Gas-phase clusters (no slab prefix, including a 3D vacuum box with
    ``pbc=True``) use the same core overlay as pair selection (fingerprint +
    Kabsch + spatial rematch). Adsorbate blocks are matched in that overlaid
    frame.
    ``perturb_sigma``: optional Gaussian displacement (Å) on interior images only.
    ``rng``: optional NumPy Generator when ``perturb_sigma`` > 0.

    If ``n_slab`` + ``n_core_mobile`` + ``n_adsorbate_mobile`` equals
    ``len(atoms)``, match endpoints per slab / core / adsorbate block instead
    of one global permutation. When ``adsorbate_fragment_lengths`` is provided,
    adsorbate fragments are COM-matched before intra-fragment fingerprinting.

    For constrained slab systems we always interpolate with
    ``apply_constraint=False``; constraints remain attached and are enforced
    during subsequent NEB optimization.

    When block sizes match and ``adsorbate_fragment_lengths`` are set, rigid
    adsorbate fragments (endpoint distances agreeing within
    ``NEB_RIGID_FRAGMENT_TOLERANCE_A``) are kept out of Cartesian IDPP: only the
    slab, cluster, and one binding anchor per fragment are interpolated, then
    each fragment is rebuilt from a rigid pose about that anchor so bond lengths
    stay exact and the fragment tracks the binding site.
    ``neb_interpolation_bond_tolerance_a`` is only the post-interpolation
    FixBondLengths stretch diagnostic (warns, never raises).
    """
    validate_atoms(atoms1)
    validate_atoms(atoms2)
    _validate_neb_endpoint_species(
        atoms1, atoms2, require_same_order=(not align_endpoints)
    )

    a1_copy = copy_atoms(atoms1)
    a2_copy = copy_atoms(atoms2)
    orig_a2_pos = a2_copy.get_positions().copy()
    orig_a2_nums = a2_copy.numbers.copy()
    orig_a2_cell = _cell_array(a2_copy.cell).copy()

    surface_cell_remap = neb_surface_cell_remap
    if align_endpoints and system_type is not None:
        system_policy = get_system_policy(system_type)
        surface_cell_remap = (
            system_policy.neb_surface_cell_remap and neb_surface_cell_remap
        )

    used_symmetry_copy = False
    if align_endpoints:
        n_slab_i = int(n_slab)
        n_atom = len(a1_copy)
        surface_pbc = _requires_surface_pbc_alignment(a1_copy, n_slab=n_slab_i)
        mic_cell, mic_pbc = _mic_matching_context(a1_copy, n_slab=n_slab_i)
        react_edges = (
            _bond_edge_set(a1_copy, connectivity_factor, use_mic=True)
            if surface_pbc
            else None
        )
        if (
            n_core_mobile is not None
            and n_adsorbate_mobile is not None
            and n_slab_i + int(n_core_mobile) + int(n_adsorbate_mobile) == n_atom
        ):
            n_core_b = int(n_core_mobile)
            n_ads_b = int(n_adsorbate_mobile)
            if n_core_b == 0:
                _match_adsorbate_block(
                    a1_copy,
                    a2_copy,
                    n_slab_i,
                    0,
                    n_ads_b,
                    mic_cell=mic_cell,
                    mic_pbc=mic_pbc,
                    adsorbate_fragment_lengths=adsorbate_fragment_lengths,
                )
                if surface_pbc:
                    pos_j, used_symmetry_copy = align_product_for_neb(
                        a1_copy,
                        a2_copy.get_positions(),
                        n_slab=n_slab_i,
                        surface_cell_remap=surface_cell_remap,
                        surface_max_lattice_shift=neb_surface_max_lattice_shift,
                        n_core_mobile=0,
                        allow_symmetry_copies=allow_symmetry_copies,
                        connectivity_factor=connectivity_factor,
                        react_edges=react_edges,
                    )
                    a2_copy.set_positions(pos_j, apply_constraint=False)
            else:
                pos_j, nums_j = _overlay_product_core(
                    a1_copy,
                    a2_copy.get_positions(),
                    np.asarray(a2_copy.numbers, dtype=int),
                    n_slab=n_slab_i,
                    n_core=n_core_b,
                    mic_cell=mic_cell,
                    mic_pbc=mic_pbc,
                    max_lattice_shift=neb_surface_max_lattice_shift,
                )
                if surface_pbc and not freeze_core_geometry:
                    pos_j, used_symmetry_copy = align_product_for_neb(
                        a1_copy,
                        pos_j,
                        n_slab=n_slab_i,
                        surface_cell_remap=surface_cell_remap,
                        surface_max_lattice_shift=neb_surface_max_lattice_shift,
                        n_core_mobile=n_core_b,
                        allow_symmetry_copies=allow_symmetry_copies,
                        connectivity_factor=connectivity_factor,
                        react_edges=react_edges,
                        core_only_components=True,
                    )
                if freeze_core_geometry:
                    pos_j = pos_j.copy()
                    pos_j[n_slab_i : n_slab_i + n_core_b] = a1_copy.get_positions()[
                        n_slab_i : n_slab_i + n_core_b
                    ]
                a2_copy.set_positions(pos_j, apply_constraint=False)
                a2_copy.numbers = nums_j
                _match_adsorbate_block(
                    a1_copy,
                    a2_copy,
                    n_slab_i,
                    n_core_b,
                    n_ads_b,
                    mic_cell=mic_cell,
                    mic_pbc=mic_pbc,
                    adsorbate_fragment_lengths=adsorbate_fragment_lengths,
                )
                if surface_pbc and n_ads_b > 0:
                    ads_mask = np.zeros(n_atom, dtype=bool)
                    ads_mask[n_slab_i + n_core_b : n_slab_i + n_core_b + n_ads_b] = True
                    anchor_mask = _anchor_mask(
                        a1_copy,
                        n_slab=n_slab_i,
                        fixed_mask=_fixed_atom_mask(a1_copy),
                    )
                    pbc_mic_arr = _pbc_for_mic_alignment(a1_copy.pbc)
                    axis_a, axis_b = _inplane_periodic_axes(pbc_mic_arr)
                    ads_components = _mobile_intact_components(
                        a1_copy,
                        a2_copy.get_positions(),
                        mobile_mask=ads_mask,
                        connectivity_factor=connectivity_factor,
                        react_edges=react_edges,
                    )
                    snapped_pos = _collective_mobile_lattice_snap(
                        a1_copy.get_positions(),
                        a2_copy.get_positions(),
                        _cell_array(a1_copy.cell),
                        pbc_mic_arr,
                        ads_components,
                        axis_a=axis_a,
                        axis_b=axis_b,
                        max_shift=neb_surface_max_lattice_shift,
                        enable_cell_remap=surface_cell_remap,
                        score_mask=ads_mask,
                        anchor_mask=anchor_mask,
                    )
                    a2_copy.set_positions(snapped_pos, apply_constraint=False)
        else:
            pos_j = _reorder_product_to_match_reactant(
                a1_copy,
                a2_copy,
                n_slab=n_slab_i,
                max_lattice_shift=neb_surface_max_lattice_shift,
            )
            pos_j, used_symmetry_copy = align_product_for_neb(
                a1_copy,
                pos_j,
                n_slab=n_slab_i,
                surface_cell_remap=surface_cell_remap,
                surface_max_lattice_shift=neb_surface_max_lattice_shift,
                n_core_mobile=n_core_mobile,
                allow_symmetry_copies=allow_symmetry_copies,
                connectivity_factor=connectivity_factor,
                react_edges=react_edges,
            )
            if not surface_pbc:
                n_fit = (
                    int(n_core_mobile)
                    if n_core_mobile is not None and int(n_core_mobile) > 0
                    else n_atom
                )
                pos_j, nums_j = _rematch_gas_core_and_kabsch(
                    a1_copy,
                    pos_j,
                    np.asarray(a2_copy.numbers, dtype=int),
                    n_core=n_fit,
                )
                a2_copy.numbers = nums_j
            a2_copy.set_positions(pos_j, apply_constraint=False)
        if surface_pbc:
            a2_copy.set_cell(a1_copy.cell)
            a2_copy.pbc = a1_copy.pbc

        # Unwrap mobile atoms into reactant's continuous R^3 frame so linear
        # seeding never splits intact moieties across PBC, while intra-image
        # IDPP distances remain periodic (mic=True).
        pre_unwrap = a2_copy.get_positions().copy()
        unwrapped = consistent_product_positions(
            a1_copy,
            pre_unwrap,
            n_slab=int(n_slab),
            connectivity_factor=connectivity_factor,
            max_lattice_shift=int(neb_surface_max_lattice_shift),
            react_edges=react_edges,
        )
        moiety_unwrapped = bool(np.any(np.abs(unwrapped - pre_unwrap) > 1e-8))
        moiety_breaks_mic = False
        if moiety_unwrapped:
            a2_copy.set_positions(unwrapped, apply_constraint=False)
            a2_copy.info["scgo_moiety_unwrapped"] = True
            moiety_breaks_mic = unwrap_breaks_mic(
                a1_copy.get_positions(),
                pre_unwrap,
                unwrapped,
                cell=a1_copy.cell,
                pbc=a1_copy.pbc,
            )
            if moiety_breaks_mic:
                a2_copy.info["scgo_moiety_breaks_mic"] = True
        if used_symmetry_copy:
            a2_copy.info["scgo_symmetry_copy"] = True

        a2_transformed = (
            used_symmetry_copy
            or moiety_unwrapped
            or not np.array_equal(a2_copy.numbers, orig_a2_nums)
            or not np.allclose(a2_copy.get_positions(), orig_a2_pos, atol=1e-12)
            or not np.allclose(_cell_array(a2_copy.cell), orig_a2_cell, atol=1e-12)
        )
        if a2_transformed:
            _clear_cached_energy_tags(a2_copy)
        # Re-align FixBondLengths on a2_copy to reactant's index frame so
        # permuted fragments never carry stale pre-alignment bond pairs.
        if a1_copy.constraints and a2_copy.constraints:
            _align_fixbondlengths_to_reactant(a2_copy, a1_copy.constraints)
    else:
        moiety_breaks_mic = False

    # Validate species ordering matches reactant unconditionally before building images.
    if not np.array_equal(a2_copy.numbers, a1_copy.numbers):
        raise SCGOValidationError(
            "Aligned product species do not match reactant species: "
            f"{a2_copy.get_chemical_symbols()} vs {a1_copy.get_chemical_symbols()}"
        )

    n_slab_i = int(n_slab)
    n_core_i = int(n_core_mobile) if n_core_mobile is not None else 0
    n_ads_i = int(n_adsorbate_mobile) if n_adsorbate_mobile is not None else 0
    linear_seed_mic = False if moiety_breaks_mic else bool(mic)

    n_images_i, _k_unused, _steps_unused = resolve_neb_band_params(
        a1_copy,
        a2_copy,
        neb_n_images=n_images,
        neb_spring_constant=0.1,
        neb_steps=100,
        system_type=system_type,
        n_slab=n_slab_i,
        mic=linear_seed_mic,
    )

    interiors = [copy_atoms(a1_copy) for _ in range(n_images_i)]
    for img in interiors:
        _clear_cached_energy_tags(img)
    images = [a1_copy, *interiors, a2_copy]

    use_rigid_pose = (
        neb_interpolation_bond_tolerance_a is not None
        and adsorbate_fragment_lengths is not None
        and len(adsorbate_fragment_lengths) > 0
        and n_core_mobile is not None
        and n_adsorbate_mobile is not None
        and n_slab_i + n_core_i + n_ads_i == len(a1_copy)
        and (n_slab_i > 0 or n_core_i > 0)
        and sum(int(x) for x in adsorbate_fragment_lengths) == n_ads_i
    )
    raw_fixed_indices: set[int] = extract_fixatoms_indices(a1_copy)
    if n_slab_i > 0 and not raw_fixed_indices:
        raw_fixed_indices.update(range(min(n_slab_i, len(a1_copy))))
    if freeze_core_geometry and n_core_i > 0 and n_slab_i + n_core_i <= len(a1_copy):
        raw_fixed_indices.update(range(n_slab_i, n_slab_i + n_core_i))
        p_pin = a2_copy.get_positions().copy()
        core_ref = a1_copy.get_positions()[n_slab_i : n_slab_i + n_core_i]
        if (
            float(np.max(np.abs(p_pin[n_slab_i : n_slab_i + n_core_i] - core_ref)))
            > 1e-8
        ):
            p_pin[n_slab_i : n_slab_i + n_core_i] = core_ref
            a2_copy.set_positions(p_pin, apply_constraint=False)
            _clear_cached_energy_tags(a2_copy)
    r_all = a1_copy.get_positions()
    p_all_ep = a2_copy.get_positions()
    fixed_interp_indices: set[int] = {
        g_i
        for g_i in raw_fixed_indices
        if float(np.linalg.norm(p_all_ep[g_i] - r_all[g_i])) <= 1e-8
    }

    agreed_bonds = (
        _agreed_fixbondlengths_pairs(
            a1_copy,
            a2_copy,
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            mic=bool(mic),
        )
        if neb_interpolation_bond_tolerance_a is not None
        else []
    )

    posed_atoms: set[int] = set()
    if use_rigid_pose and adsorbate_fragment_lengths is not None:
        posed_atoms = _apply_rigid_adsorbate_pose_interpolation(
            images,
            method=method,
            mic=bool(mic),
            linear_mic=linear_seed_mic,
            n_slab=n_slab_i,
            n_core=n_core_i,
            fragment_lengths=list(adsorbate_fragment_lengths),
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            fixed_global_indices=fixed_interp_indices or None,
            agreed_bond_pairs=agreed_bonds,
        )
    else:
        _interpolate_band_subset(
            images,
            range(len(a1_copy)),
            method=method,
            mic=bool(mic),
            linear_mic=linear_seed_mic,
            fixed_global_indices=fixed_interp_indices or None,
            agreed_bond_pairs=agreed_bonds,
        )

    if (
        method == "linear"
        and neb_interpolation_bond_tolerance_a is not None
        and len(images) > 2
        and (n_slab_i > 0 or n_core_i > 0)
    ):
        _restore_agreed_fixbondlengths(
            images,
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            mic=bool(mic),
            com_mic=linear_seed_mic,
            exclude_atoms=posed_atoms or None,
            n_slab=n_slab_i,
            n_core=n_core_i,
        )

    # Steric projection on interior IDPP images to relieve residual clash artifacts
    # while keeping fixed atoms and rigid fragments intact.
    if method == "idpp" and len(images) > 2 and len(a1_copy) > n_slab_i:
        all_zs = sorted({int(z) for z in a1_copy.get_atomic_numbers()})
        soft_blmin = build_blmin_from_zs(
            all_zs,
            ratio=min(
                BLMIN_RATIO_DEFAULT,
                max(_IDPP_STERIC_CLASH_FACTOR, float(CLASH_HARD_CAP_FACTOR) + 0.15),
            ),
        )
        mob_tags = np.arange(-1, -(len(a1_copy) - n_slab_i) - 1, -1, dtype=int)
        rigid_merge_edges: list[tuple[int, int]] = list(agreed_bonds)
        if posed_atoms and adsorbate_fragment_lengths:
            for grp in _adsorbate_fragment_slices(
                n_slab=n_slab_i,
                n_core=n_core_i,
                fragment_lengths=adsorbate_fragment_lengths,
            ):
                if len(grp) >= 2 and any(g in posed_atoms for g in grp):
                    for k_g in range(len(grp) - 1):
                        rigid_merge_edges.append((grp[k_g], grp[k_g + 1]))
        rigid_groups = (
            [
                sorted(grp_members)
                for grp_members in union_find_components_from_edges(
                    rigid_merge_edges
                ).values()
                if len(grp_members) >= 2
            ]
            if rigid_merge_edges
            else []
        )
        for gid, grp in enumerate(rigid_groups, start=1):
            for g_atom in grp:
                if g_atom >= n_slab_i:
                    mob_tags[g_atom - n_slab_i] = gid
        mob_mov_mask = np.array(
            [g_i not in fixed_interp_indices for g_i in range(n_slab_i, len(a1_copy))],
            dtype=bool,
        )
        if bool(np.any(mob_mov_mask)):
            slab_ref = a1_copy[:n_slab_i] if n_slab_i > 0 else None
            mob_nums = a1_copy.get_atomic_numbers()[n_slab_i:]
            for img in images[1:-1]:
                dists, ri, rj = _mobile_pair_distances(
                    img,
                    n_slab=n_slab_i,
                    mic=bool(mic),
                    include_slab=(n_slab_i > 0),
                )
                if dists.size > 0 and bool(
                    np.any(dists < (ri + rj) * _IDPP_STERIC_CLASH_FACTOR)
                ):
                    p_all = img.get_positions().copy()
                    p_all[n_slab_i:] = project_steric_and_connectivity(
                        p_all[n_slab_i:],
                        mob_nums,
                        soft_blmin,
                        cell=img.get_cell(),
                        pbc=img.get_pbc(),
                        tags=mob_tags,
                        use_tags=bool(rigid_groups),
                        movable_mask=mob_mov_mask,
                        slab=slab_ref,
                        test_dist_to_slab=n_slab_i > 0,
                        use_mic=bool(mic),
                        check_connectivity=False,
                        max_steps=6,
                        margin=0.01,
                    )
                    img.set_positions(p_all, apply_constraint=False)

    if neb_interpolation_bond_tolerance_a is not None and len(images) > 2:
        _warn_if_interpolated_bonds_stretch(
            images,
            tol=float(neb_interpolation_bond_tolerance_a),
            mic=bool(mic),
            verbosity=verbosity,
        )

    if perturb_sigma > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        for img in images[1:-1]:
            disp = rng.normal(
                scale=float(perturb_sigma), size=img.get_positions().shape
            )
            fixed_mask = _fixed_atom_mask(img)
            if n_slab_i > 0:
                fixed_mask[: min(n_slab_i, len(img))] = True
            if np.any(fixed_mask):
                disp[fixed_mask] = 0.0
            img.set_positions(img.get_positions() + disp, apply_constraint=False)

    if freeze_core_geometry and n_core_i > 0 and n_slab_i + n_core_i <= len(a1_copy):
        ref_core_pos = a1_copy.get_positions()[n_slab_i : n_slab_i + n_core_i].copy()
        for img in images:
            pos = img.get_positions().copy()
            pos[n_slab_i : n_slab_i + n_core_i] = ref_core_pos
            img.set_positions(pos, apply_constraint=False)
            attach_core_fixatoms(img, n_slab=n_slab_i, n_core=n_core_i)

    return images


def _mobile_pair_index_plan(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    include_slab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute ``(pair_i, pair_j, r_i, r_j)`` for mobile (+ optional slab) pairs."""
    start = max(0, int(n_slab))
    n_tot = len(atoms)
    n_mob = max(0, n_tot - start)
    use_slab = bool(include_slab and start > 0 and n_mob >= 1)
    if n_mob < 2 and not use_slab:
        empty_i = np.empty(0, dtype=int)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_i, empty_f, empty_f
    all_radii = np.array(
        [get_covalent_radius(s) for s in atoms.get_chemical_symbols()], dtype=float
    )
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    if n_mob >= 2:
        mi, mj = triu_indices_cached(n_mob)
        i_parts.append(mi + start)
        j_parts.append(mj + start)
    if use_slab:
        si, sm = np.meshgrid(
            np.arange(start, dtype=int),
            np.arange(start, n_tot, dtype=int),
            indexing="ij",
        )
        i_parts.append(si.ravel())
        j_parts.append(sm.ravel())
    pair_i = np.concatenate(i_parts)
    pair_j = np.concatenate(j_parts)
    return pair_i, pair_j, all_radii[pair_i], all_radii[pair_j]


def _mobile_pair_distances(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    mic: bool = False,
    include_slab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mobile pair distances (and optional slab-mobile pairs) with covalent radii."""
    pair_i, pair_j, ri, rj = _mobile_pair_index_plan(
        atoms, n_slab=n_slab, include_slab=include_slab
    )
    if pair_i.size == 0:
        empty = np.empty(0, dtype=float)
        return empty, empty, empty
    pos = atoms.get_positions()
    dlt = pos[pair_j] - pos[pair_i]
    if mic and np.any(atoms.pbc):
        dlt, _ = find_mic_fast(
            dlt, _cell_array(atoms.cell), _pbc_for_mic_alignment(atoms.pbc)
        )
    return np.linalg.norm(dlt, axis=1), ri, rj


def _endpoint_mobile_max_displacement(
    reactant: Atoms,
    product: Atoms,
    *,
    n_slab: int = 0,
    mic: bool = False,
) -> float:
    """Max Cartesian displacement of mobile atoms between aligned endpoints."""
    i0 = max(0, int(n_slab))
    dlt = product.get_positions()[i0:] - reactant.get_positions()[i0:]
    if dlt.size == 0:
        return 0.0
    if mic and bool(np.any(reactant.pbc)):
        dlt, _ = find_mic_fast(
            dlt, _cell_array(reactant.cell), _pbc_for_mic_alignment(reactant.pbc)
        )
    return float(np.linalg.norm(dlt, axis=1).max())


def neb_two_stage_barrier_floor(n_adsorbate_mobile: int | None) -> float:
    """Return initial interior-barrier floor (eV) required to run pre-climb Stage 1."""
    return (
        0.30
        if (n_adsorbate_mobile is not None and int(n_adsorbate_mobile) > 0)
        else 0.0
    )


def interpolate_kwargs_from_neb_config(
    neb_cfg: NebRunConfig,
    *,
    rng: Any,
    verbosity: int,
) -> dict[str, Any]:
    """Build :func:`interpolate_path` keyword arguments from a :class:`~scgo.utils.ts_runner_kwargs.NebRunConfig`."""
    return {
        "n_images": neb_cfg.neb_n_images,
        "method": neb_cfg.neb_interpolation_method,
        "mic": neb_cfg.neb_interpolation_mic,
        "align_endpoints": neb_cfg.neb_align_endpoints,
        "perturb_sigma": neb_cfg.neb_perturb_sigma,
        "rng": rng,
        "system_type": neb_cfg.system_type,
        "n_slab": neb_cfg.n_slab,
        "n_core_mobile": neb_cfg.n_core_mobile,
        "n_adsorbate_mobile": neb_cfg.n_adsorbate_mobile,
        "adsorbate_fragment_lengths": neb_cfg.adsorbate_fragment_lengths,
        "neb_surface_cell_remap": neb_cfg.neb_surface_cell_remap,
        "neb_surface_max_lattice_shift": neb_cfg.neb_surface_max_lattice_shift,
        "neb_interpolation_bond_tolerance_a": neb_cfg.neb_interpolation_bond_tolerance_a,
        "connectivity_factor": neb_cfg.connectivity_factor,
        "allow_symmetry_copies": not bool(neb_cfg.freeze_core_geometry),
        "freeze_core_geometry": bool(neb_cfg.freeze_core_geometry),
        "verbosity": verbosity,
    }


def neb_uses_two_stage_climb(
    climb: bool,
    neb_steps: int,
    *,
    initial_energies: list[float] | np.ndarray | None = None,
    allow_two_stage: bool = True,
    min_interior_barrier: float = 1.0,
) -> bool:
    """True when CI-NEB should relax without climb first, then enable climb.

    Two-stage helps when the IDPP band already has a *robust* interior maximum
    (climb can otherwise pin to a terminus on a messy barrier). It *hurts*:

    - endpoint-max / barrierless IDPP bands (no-climb collapses the MEP);
    - soft adsorbate hops with a shallow interior max (no-climb also flattens
      them; seen on graphite OH pairs with ~0.9 eV IDPP barriers).

    Soft interior maxima (barrier ``< min_interior_barrier``) climb from step 0.
    """
    if not (bool(climb) and int(neb_steps) >= 4 and bool(allow_two_stage)):
        return False
    if initial_energies is None:
        return True
    e = np.asarray(initial_energies, dtype=float)
    if e.size < 3 or not np.all(np.isfinite(e)):
        return True
    max_idx = int(np.argmax(e))
    if max_idx in (0, len(e) - 1):
        return False
    barrier = float(e[max_idx] - min(float(e[0]), float(e[-1])))
    return barrier >= float(min_interior_barrier)


def neb_stage1_schedule(
    max_steps: int,
    fmax: float,
    *,
    backend: str = "ase",
) -> tuple[int, float]:
    """Return ``(stage1_max_steps, stage1_fmax)`` for pre-climb NEB Stage 1.

    Shared by ASE NEB (``backend="ase"``) and TorchSim batched FIRE NEB
    (``backend="torchsim"``).
    """
    steps_i = int(max_steps)
    fmax_f = float(fmax)
    if backend == "torchsim":
        stage1_cap = (
            max(1, min(_NEB_STAGE1_TORCHSIM_MAX_STEPS_CAP, steps_i // 4))
            if steps_i >= 8
            else max(1, steps_i // 2)
        )
        return stage1_cap, max(fmax_f, _NEB_STAGE1_TORCHSIM_MIN_FMAX)
    if backend == "ase":
        return max(1, steps_i // 2), max(fmax_f, _NEB_STAGE1_ASE_MIN_FMAX)
    raise SCGOValidationError(
        f"Unknown NEB backend {backend!r}; expected 'ase' or 'torchsim'."
    )


def neb_stage2_step_budget(neb_steps: int, stage1_steps: int) -> int:
    """Climb steps left after stage 1. Shared by the serial and parallel paths."""
    return max(1, int(neb_steps) - int(stage1_steps))


def support_reference_symbols(
    symbols: Sequence[str],
    *,
    n_slab: int,
    n_core: int,
    use_slab_when_no_core: bool = True,
) -> list[str]:
    """Return covalent-scale reference symbols for the core or supporting slab."""
    syms = list(symbols)
    n_s = max(0, int(n_slab))
    n_c = max(0, int(n_core))
    if n_c > 0 and len(syms) >= n_s + n_c:
        return syms[n_s : n_s + n_c]
    if use_slab_when_no_core and n_s > 0 and len(syms) >= n_s:
        return syms[:n_s]
    return syms[n_s:] if len(syms) > n_s else syms


def _cartesian_displacement_limit(symbols: Sequence[str], gate_limit_a: float) -> float:
    """Return the Cartesian endpoint-displacement ceiling for a symbol block."""
    return max(2.4 * mean_covalent_bond_length(symbols), 3.0 * float(gate_limit_a))


def validate_initial_neb_path(
    images: list[Atoms],
    *,
    n_slab: int = 0,
    mic: bool = False,
    max_endpoint_mismatch: float | str | None = None,
    clash_distance: float = CLASH_HARD_CAP_FACTOR,
    min_endpoint_displacement: float | str | None = "auto",
    system_type: SystemType | None = None,
    n_core_mobile: int | None = None,
    ts_target_mode: str | None = None,
    freeze_core_geometry: bool = False,
    pair_ads_hop_max: float | str | None = None,
) -> None:
    """Reject degenerate/clashing/discontinuous IDPP bands before NEB."""
    if len(images) < 2:
        raise SCGOValidationError(
            "Initial NEB path rejected (clashing/discontinuous interpolation): "
            "fewer than 2 images"
        )
    for idx_img, img in enumerate(images):
        if not np.all(np.isfinite(img.get_positions())):
            raise SCGOValidationError(
                "Initial NEB path rejected (non-finite positions): "
                f"image {idx_img} contains NaN or Inf coordinates"
            )
    i0 = max(0, int(n_slab))
    mob_syms = images[0].get_chemical_symbols()[i0:] if len(images[0]) > i0 else []
    # Pre-unwrapped surface endpoints already encode the true continuous path length
    # in R^3; only apply per-atom MIC if the product was not moiety-unwrapped.
    disp_mic = bool(mic and not images[-1].info.get("scgo_moiety_breaks_mic"))
    max_disp = _endpoint_mobile_max_displacement(
        images[0], images[-1], n_slab=n_slab, mic=disp_mic
    )
    if min_endpoint_displacement is None or is_auto_sentinel(min_endpoint_displacement):
        min_disp = resolve_min_neb_endpoint_displacement(mob_syms)
    else:
        min_disp = float(min_endpoint_displacement)
    if max_disp < min_disp:
        raise SCGOValidationError(
            "Initial NEB path rejected (degenerate interpolation): "
            f"aligned endpoint mobile max displacement {max_disp:.3f} Å is below "
            f"{min_disp:.3f} Å; the endpoints are the same minimum up to "
            "permutation/symmetry and no transition path exists"
        )
    eff_t_mode = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        param_name="ts_target_mode",
    )
    if (
        system_type in CLUSTER_ADSORBATE_SYSTEM_TYPES
        and n_core_mobile is not None
        and int(n_core_mobile) > 0
        and len(mob_syms) > int(n_core_mobile)
    ):
        n_c = int(n_core_mobile)
        core_syms = mob_syms[:n_c]
        ads_syms = mob_syms[n_c:]
        resolved_mismatch = resolve_max_endpoint_mismatch(
            max_endpoint_mismatch,
            system_type=system_type,
            symbols=core_syms,
            target_mode=eff_t_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
        )
        if resolved_mismatch is not None:
            core_limit = _cartesian_displacement_limit(core_syms, resolved_mismatch)
            core_max_disp = _endpoint_mobile_max_displacement(
                images[0][: i0 + n_c],
                images[-1][: i0 + n_c],
                n_slab=n_slab,
                mic=disp_mic,
            )
            if core_max_disp > core_limit:
                raise SCGOValidationError(
                    "Initial NEB path rejected (clashing/discontinuous interpolation): "
                    f"aligned endpoint core max displacement {core_max_disp:.3f} Å exceeds "
                    f"cartesian limit {core_limit:.3f} Å"
                )
        surface_aware = system_type == "surface_cluster_adsorbate"
        _, _, _, ads_hop_limit = resolve_pair_selection_gates(
            surface_aware=surface_aware,
            adsorbate_aware=True,
            target_mode=eff_t_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
            core_symbols=core_syms,
            adsorbate_symbols=ads_syms,
            pair_ads_hop_max=pair_ads_hop_max,
        )
        if ads_hop_limit is not None:
            ads_limit = _cartesian_displacement_limit(ads_syms, ads_hop_limit)
            ads_max_disp = _endpoint_mobile_max_displacement(
                images[0][i0 + n_c :],
                images[-1][i0 + n_c :],
                n_slab=0,
                mic=disp_mic,
            )
            if ads_max_disp > ads_limit:
                raise SCGOValidationError(
                    "Initial NEB path rejected (clashing/discontinuous interpolation): "
                    f"aligned endpoint adsorbate max displacement {ads_max_disp:.3f} Å exceeds "
                    f"cartesian limit {ads_limit:.3f} Å"
                )
    else:
        resolved_mismatch = resolve_max_endpoint_mismatch(
            max_endpoint_mismatch,
            system_type=system_type,
            symbols=mob_syms,
            target_mode=eff_t_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
        )
        if resolved_mismatch is not None:
            cartesian_limit = _cartesian_displacement_limit(mob_syms, resolved_mismatch)
            if max_disp > cartesian_limit:
                raise SCGOValidationError(
                    "Initial NEB path rejected (clashing/discontinuous interpolation): "
                    f"aligned endpoint mobile max displacement {max_disp:.3f} Å exceeds "
                    f"cartesian limit {cartesian_limit:.3f} Å"
                )
    interiors = images[1:-1] if len(images) > 2 else images
    factor = float(clash_distance)
    pair_i, pair_j, ri, rj = _mobile_pair_index_plan(
        images[0], n_slab=n_slab, include_slab=(int(n_slab) > 0)
    )
    if pair_i.size > 0:
        thresh = (ri + rj) * factor
        use_mic_img = bool(mic and np.any(images[0].pbc))
        cell_arr = _cell_array(images[0].cell) if use_mic_img else None
        pbc_arr = _pbc_for_mic_alignment(images[0].pbc) if use_mic_img else None
        for i, img in enumerate(interiors, start=1):
            pos = img.get_positions()
            dlt = pos[pair_j] - pos[pair_i]
            if use_mic_img and cell_arr is not None and pbc_arr is not None:
                dlt, _ = find_mic_fast(dlt, cell_arr, pbc_arr)
            dists = np.linalg.norm(dlt, axis=1)
            bad = dists < thresh
            if np.any(bad):
                k = int(np.flatnonzero(bad)[0])
                raise SCGOValidationError(
                    "Initial NEB path rejected (clashing/discontinuous interpolation): "
                    f"image {i} mobile pair {float(dists[k]):.3f} Å < "
                    f"{float(thresh[k]):.3f} Å "
                    f"(neb_prescreen_clash_distance={factor:.3f} x covalent sum)"
                )


def build_validated_neb_band_from_cfg(
    atom_i: Atoms,
    atom_j: Atoms,
    neb_cfg: NebRunConfig,
    *,
    rng: Any,
    verbosity: int,
    relaxer: Any | None = None,
    calculator: Any | None = None,
    prebuilt_band: Sequence[Atoms] | None = None,
    prepare_endpoints_fn: Callable[..., tuple[Atoms, Atoms]] = prepare_neb_endpoints,
    align_polish_fn: Callable[
        ..., tuple[Atoms, Atoms]
    ] = align_and_polish_frozen_core_pair,
    interpolate_fn: Callable[..., list[Atoms]] = interpolate_path,
    validate_path_fn: Callable[..., None] = validate_initial_neb_path,
) -> list[Atoms]:
    """Prepare endpoints, build (or constrain prebuilt) NEB band, and validate geometry."""
    if prebuilt_band is not None:
        imgs = list(prebuilt_band)
        if imgs and imgs[-1].info.get("scgo_band_geom_verified"):
            return imgs
        react_ep, prod_ep = prepare_endpoints_fn(atom_i, atom_j, neb_cfg)
        apply_endpoint_constraints_to_band(imgs, react_ep, prod_ep)
    else:
        react_ep, prod_ep = prepare_endpoints_fn(atom_i, atom_j, neb_cfg)
        react_ep, prod_ep = align_polish_fn(
            react_ep, prod_ep, neb_cfg, relaxer=relaxer, calculator=calculator
        )
        imgs = interpolate_fn(
            react_ep,
            prod_ep,
            **interpolate_kwargs_from_neb_config(neb_cfg, rng=rng, verbosity=verbosity),
        )
        if (
            imgs
            and "scgo_frozen_core_product_energy" in prod_ep.info
            and "scgo_frozen_core_product_energy" not in imgs[-1].info
        ):
            imgs[-1].info["scgo_frozen_core_product_energy"] = prod_ep.info[
                "scgo_frozen_core_product_energy"
            ]
    validate_path_fn(
        imgs,
        n_slab=neb_cfg.n_slab,
        mic=neb_cfg.neb_interpolation_mic,
        max_endpoint_mismatch=neb_cfg.max_endpoint_mismatch,
        clash_distance=neb_cfg.neb_prescreen_clash_distance,
        system_type=neb_cfg.system_type,
        n_core_mobile=neb_cfg.n_core_mobile,
        ts_target_mode=neb_cfg.ts_target_mode,
        freeze_core_geometry=bool(neb_cfg.freeze_core_geometry),
        pair_ads_hop_max=neb_cfg.pair_ads_hop_max,
    )
    if imgs:
        imgs[-1].info["scgo_band_geom_verified"] = True
    return imgs


def should_prescreen_neb_energy_profile(
    max_endpoint_mismatch: float | str | None,
    min_saddle_prominence: float | None,
    neb_max_spurious_barrier: float | None,
) -> bool:
    """Return True when any pre-NEB energy-profile gate is enabled."""
    return (
        max_endpoint_mismatch is not None
        or min_saddle_prominence is not None
        or neb_max_spurious_barrier is not None
    )


def build_ts_torchsim_relaxer(
    *,
    torchsim_params: dict[str, Any] | None = None,
    neb_steps: int | str | None = None,
    parallel_neb_max_batch_atoms: int | None = None,
    neb_cfg: NebRunConfig | None = None,
    minima: Sequence[tuple[float, Atoms]] | None = None,
    relaxer_cls: Any | None = None,
) -> Any:
    """Build a ``TorchSimBatchRelaxer`` with resolved TS ``max_steps`` and atom budget."""
    raw_params = (
        torchsim_params
        if torchsim_params is not None
        else (neb_cfg.torchsim_params if neb_cfg is not None else None)
    )
    tp_clean = dict(raw_params or {})
    if is_auto_sentinel(tp_clean.get("max_steps")):
        resolved_steps: int | None = None
        if neb_steps is not None and not is_auto_sentinel(neb_steps):
            resolved_steps = int(neb_steps)
        elif neb_cfg is not None:
            sample_mob_syms = (
                minima[0][1].get_chemical_symbols()[max(0, int(neb_cfg.n_slab)) :]
                if minima
                else []
            )
            _def_imgs, _def_k, resolved_steps = resolve_neb_band_params(
                neb_n_images=neb_cfg.neb_n_images,
                neb_spring_constant=neb_cfg.neb_spring_constant,
                neb_steps=neb_cfg.neb_steps,
                system_type=neb_cfg.system_type,
                n_slab=neb_cfg.n_slab,
                fmax=float(neb_cfg.neb_fmax),
                mobile_symbols=sample_mob_syms,
            )
        if resolved_steps is not None:
            tp_clean["max_steps"] = int(resolved_steps)
    budget = (
        parallel_neb_max_batch_atoms
        if parallel_neb_max_batch_atoms is not None
        else (neb_cfg.parallel_neb_max_batch_atoms if neb_cfg is not None else None)
    )
    if budget is not None and int(budget) > 0:
        tp_clean.setdefault("expected_max_atoms", int(budget))
        tp_clean.setdefault("max_atoms_to_try", int(budget))
    cls = relaxer_cls if relaxer_cls is not None else _tsh.TorchSimBatchRelaxer
    return cls(**tp_clean)


def validate_initial_neb_energy_profile(
    energies: list[float] | np.ndarray,
    *,
    max_spurious_barrier: float | None = MAX_SPURIOUS_NEB_BARRIER_EV,
    reference_reactant_energy: float | None = None,
    reference_product_energy: float | None = None,
    max_endpoint_energy_drift: float = 0.5,
    min_saddle_prominence: float | None = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
) -> None:
    """Reject IDPP bands with absurdly high barriers (discontinuous paths).

    Endpoint-max IDPP profiles are allowed: climbing NEB can still locate an
    interior saddle after the band relaxes (observed for adsorbate OH hops).
    Huge barriers (tens of eV) usually indicate a discontinuous hop.

    When reference endpoint energies are supplied (canonical minima energies),
    also reject bands whose aligned endpoint single-points drifted by more than
    ``max_endpoint_energy_drift`` — a signature of registry-breaking alignment.

    When ``min_saddle_prominence`` is set, reject interior maxima that sit less
    than that above *both* endpoints (one-sided slides that CI-NEB collapses).
    """
    e = np.asarray(energies, dtype=float)
    if e.size < 3:
        return
    if not np.all(np.isfinite(e)):
        raise SCGOValidationError(
            "Initial NEB path rejected (energy profile): non-finite image energies"
        )
    if max_spurious_barrier is not None:
        barrier = float(e.max() - min(float(e[0]), float(e[-1])))
        if barrier > float(max_spurious_barrier):
            raise SCGOValidationError(
                "Initial NEB path rejected (energy profile): "
                f"IDPP barrier {barrier:.3f} eV exceeds "
                f"neb_max_spurious_barrier={float(max_spurious_barrier):.3f} eV "
                "(likely discontinuous)"
            )
    drift_limit = float(max_endpoint_energy_drift)
    if reference_reactant_energy is not None:
        drift_r = abs(float(e[0]) - float(reference_reactant_energy))
        if drift_r > drift_limit:
            raise SCGOValidationError(
                "Initial NEB path rejected (energy profile): "
                f"aligned reactant energy drifted by {drift_r:.3f} eV "
                f"(limit {drift_limit:.3f} eV)"
            )
    if reference_product_energy is not None:
        drift_p = abs(float(e[-1]) - float(reference_product_energy))
        if drift_p > drift_limit:
            raise SCGOValidationError(
                "Initial NEB path rejected (energy profile): "
                f"aligned product energy drifted by {drift_p:.3f} eV "
                f"(limit {drift_limit:.3f} eV)"
            )
    # Prominence gate only when validating against canonical minima (adsorbate
    # TorchSim path). Unit/mock bands without references keep the looser check.
    if (
        min_saddle_prominence is not None
        and reference_reactant_energy is not None
        and reference_product_energy is not None
    ):
        max_idx = int(np.argmax(e))
        if max_idx not in (0, len(e) - 1):
            prominence = float(e[max_idx] - max(float(e[0]), float(e[-1])))
            if prominence < float(min_saddle_prominence):
                raise SCGOValidationError(
                    "Initial NEB path rejected (energy profile): "
                    f"interior max prominence {prominence:.3f} eV is below "
                    f"min_saddle_prominence={float(min_saddle_prominence):.3f} eV "
                    "(one-sided slide)"
                )


def _forces_from_relaxer(
    relaxer: Any,
    displaced: Sequence[Atoms],
) -> list[np.ndarray]:
    """Batched single-point raw PES forces via ``relaxer.relax_batch(..., steps=0)``."""
    if not displaced:
        return []
    clean: list[Atoms] = []
    for img in displaced:
        if img.constraints:
            c = img.copy()
            c.set_constraint([])
            clean.append(c)
        else:
            clean.append(img)
    had_preserve = hasattr(relaxer, "preserve_frame")
    old_preserve = getattr(relaxer, "preserve_frame", True)
    if had_preserve:
        relaxer.preserve_frame = True
    try:
        batch = relaxer.relax_batch(clean, steps=0)
    finally:
        if had_preserve:
            relaxer.preserve_frame = old_preserve
    out: list[np.ndarray] = []
    for _energy, evaluated in batch:
        forces = evaluated.arrays.get("forces")
        if forces is None and evaluated.calc is not None:
            with contextlib.suppress(AttributeError, NotImplementedError):
                forces = evaluated.get_forces()
        if forces is None or getattr(forces, "size", 0) == 0:
            raise SCGORuntimeError(
                "TorchSim single-point evaluation did not return forces."
            )
        out.append(np.asarray(forces, dtype=float))
    return out


def evaluate_neb_image_energies(images: Sequence[Atoms], relaxer: Any) -> list[float]:
    """Single-point energies for a NEB band via TorchSim ``relax_batch(steps=0)``.

    Attaches energy/forces onto each live image for later NEB force reuse.
    """
    batch = relaxer.relax_batch(list(images), steps=0)
    energies: list[float] = []
    for atoms, (energy, relaxed_atoms) in zip(images, batch, strict=True):
        attach_singlepoint_from_relax_output(
            atoms, energy, relaxed_atoms, require_forces=True
        )
        energies.append(float(energy))
    return energies


def evaluate_bands_single_point(
    bands: Sequence[Sequence[Atoms]],
    relaxer: Any,
) -> list[list[float]]:
    """Batched single-point energies across multiple NEB bands via ``relax_batch(steps=0)``."""
    if not bands:
        return []
    flat = [img for band in bands for img in band]
    if not flat:
        return [[] for _ in bands]
    flat_energies = evaluate_neb_image_energies(flat, relaxer)
    results: list[list[float]] = []
    offset = 0
    for band in bands:
        n = len(band)
        results.append([float(e) for e in flat_energies[offset : offset + n]])
        offset += n
    return results


def evaluate_neb_image_energies_ase(images: list[Atoms]) -> list[float]:
    """Single-point energies for a NEB band with ASE calculator-backed images."""
    return [float(img.get_potential_energy()) for img in images]


def idpp_band_optimization_priority(
    energies: list[float] | np.ndarray,
    *,
    min_saddle_prominence: float = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    robust_prominence: float = 0.35,
) -> tuple[int, float, float]:
    """Sort key for NEB attempt order (higher tier ``[0]``, then ascending ``[1], [2]``).

    Explicit 3-tier interior ranking over endpoint-max and sub-threshold bands:

    - Clear barriers (``prominence >= max(min_saddle_prominence, robust_prominence)``)
      use ``(3, prominence, barrier)`` so simpler elementary barriers run first.
    - Shallow barriers (``min_saddle_prominence <= prominence < robust_prominence``)
      use ``(2, -prominence, barrier)`` so they sort immediately after clear
      barriers and in *descending* prominence order (stronger shallow diffusion
      barriers outrank torsional noise), while still beating tier-1 endpoint-max
      slides.
    - Endpoint-max bands use ``(1, barrier, 0.0)``.
    - Sub-threshold / invalid bands use tier ``0``.
    """
    e = np.asarray(energies, dtype=float)
    if e.size < 3 or not np.all(np.isfinite(e)):
        return (0, 0.0, 0.0)
    max_idx = int(np.argmax(e))
    barrier = float(e[max_idx] - min(float(e[0]), float(e[-1])))
    if max_idx in (0, len(e) - 1):
        return (1, barrier, 0.0)
    prominence = float(e[max_idx] - max(float(e[0]), float(e[-1])))
    if prominence < float(min_saddle_prominence):
        return (0, prominence, barrier)
    robust_floor = max(float(min_saddle_prominence), float(robust_prominence))
    if prominence >= robust_floor:
        return (3, prominence, barrier)
    return (2, -prominence, barrier)


def make_ts_result(
    *,
    pair_id: str,
    n_images: int | str,
    spring_constant: float | str,
    use_torchsim: bool,
    fmax: float,
    neb_steps: int | str | None,
    interpolation_method: str,
    climb: bool,
    align_endpoints: bool,
    perturb_sigma: float,
    neb_interpolation_mic: bool,
    neb_tangent_method: str,
    use_parallel_neb: bool = False,
    reactant_energy: float | None = None,
    product_energy: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a normalized TS-result dict (failure shape, success-promoted later)."""
    return {
        "status": "failed",
        "pair_id": pair_id,
        "neb_converged": False,
        "n_images": n_images,
        "spring_constant": spring_constant,
        "reactant_energy": float(reactant_energy)
        if reactant_energy is not None
        else None,
        "product_energy": float(product_energy) if product_energy is not None else None,
        "ts_energy": None,
        "ts_image_index": None,
        "barrier_height": None,
        "barrier_forward": None,
        "barrier_reverse": None,
        "transition_state": None,
        "error": error,
        "use_torchsim": bool(use_torchsim),
        "use_parallel_neb": bool(use_parallel_neb),
        "fmax": float(fmax),
        "neb_steps": int(neb_steps)
        if isinstance(neb_steps, (int, np.integer))
        else neb_steps,
        "interpolation_method": interpolation_method,
        "climb": bool(climb),
        "align_endpoints": bool(align_endpoints),
        "perturb_sigma": float(perturb_sigma),
        "neb_interpolation_mic": bool(neb_interpolation_mic),
        "neb_tangent_method": neb_tangent_method,
        "final_fmax": None,
        "steps_taken": None,
        "n_imaginary_modes": None,
        "saddle_verified": False,
        "ts_imaginary_freq_cm": None,
        "ts_mode_tangent_overlap": None,
        **dict.fromkeys(TS_MECHANISM_KEYS),
    }


def make_ts_result_from_config(
    neb_cfg: NebRunConfig,
    *,
    pair_id: str,
    use_torchsim: bool,
    use_parallel_neb: bool = False,
    reactant_energy: float | None = None,
    product_energy: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """``make_ts_result`` filled from ``neb_cfg`` NEB fields."""
    res = make_ts_result(
        pair_id=pair_id,
        n_images=neb_cfg.neb_n_images,
        spring_constant=neb_cfg.neb_spring_constant,
        use_torchsim=use_torchsim,
        fmax=neb_cfg.neb_fmax,
        neb_steps=neb_cfg.neb_steps,
        interpolation_method=neb_cfg.neb_interpolation_method,
        climb=neb_cfg.neb_climb,
        align_endpoints=neb_cfg.neb_align_endpoints,
        perturb_sigma=neb_cfg.neb_perturb_sigma,
        neb_interpolation_mic=neb_cfg.neb_interpolation_mic,
        neb_tangent_method=neb_cfg.neb_tangent_method,
        use_parallel_neb=use_parallel_neb,
        reactant_energy=reactant_energy,
        product_energy=product_energy,
        error=error,
    )
    res["ts_target_mode"] = neb_cfg.ts_target_mode
    res["freeze_core_geometry"] = bool(neb_cfg.freeze_core_geometry)
    return res


def minima_provenance_dict(minima: list, idx: int) -> dict[str, Any]:
    """Extract per-minimum GO provenance for JSON serialization."""
    if not minima or idx < 0 or idx >= len(minima):
        logger.warning(
            "Invalid minima index %s for %d minima; returning empty provenance",
            idx,
            len(minima) if minima else 0,
        )
        return {}

    energy, atoms = minima[idx]
    return {
        "run_id": get_tag(atoms, "run_id"),
        "source_db": get_tag(atoms, "source_db"),
        "source_db_relpath": get_tag(atoms, "source_db_relpath"),
        "systems_row_id": get_tag(atoms, "systems_row_id"),
        "confid": get_tag(atoms, "confid"),
        "gaid": get_tag(atoms, "gaid"),
        "unique_id": get_tag(atoms, "unique_id"),
        "final_id": get_tag(atoms, "final_id"),
        "energy": float(energy) if energy is not None else None,
    }


def attach_minima_traceability(
    result: dict[str, Any],
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
) -> None:
    """Record minima list indices and endpoint provenance on one TS result."""
    result["minima_indices"] = [int(i), int(j)]
    result["minima_provenance"] = [
        minima_provenance_dict(minima, i),
        minima_provenance_dict(minima, j),
    ]


def classify_cluster_adsorbate_ts_mechanism(
    images: Sequence[Atoms],
    *,
    ts_index: int | None,
    lowest_mode_cartesian: np.ndarray | None = None,
    system_type: SystemType | None = None,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    use_mic: bool = False,
    max_lattice_shift: int = 1,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None = None,
    pair_core_rms_max: float | str | None = None,
    pair_ads_hop_min: float | str | None = None,
    pair_ads_hop_max: float | str | None = None,
) -> dict[str, Any]:
    """Classify a nanoparticle + adsorbate TS into adsorbate hop vs core restructuring.

    Uses mass-independent Cartesian displacement fractions from the constrained
    saddle eigenvector (falling back to the MIC central NEB tangent at
    ``ts_index`` when Hessian eigenvectors are unavailable) together with
    ``endpoint_core_rms``, ``ts_core_rms``, and ``endpoint_ads_hop``.
    """
    empty: dict[str, Any] = {
        **dict.fromkeys(TS_MECHANISM_KEYS),
        "target_ok": True,
        "target_error": None,
    }
    if system_type is not None and system_type not in CLUSTER_ADSORBATE_SYSTEM_TYPES:
        return empty
    if (
        len(images) < 3
        or n_core_mobile is None
        or n_adsorbate_mobile is None
        or int(n_core_mobile) <= 0
        or int(n_adsorbate_mobile) <= 0
    ):
        return empty
    n_slab_i = max(0, int(n_slab))
    n_core = int(n_core_mobile)
    n_ads = int(n_adsorbate_mobile)
    n_total = len(images[0])
    if n_slab_i + n_core + n_ads != n_total:
        return empty

    endpoint_core_rms, endpoint_ads_hop = _pair_overlay_metrics(
        images[0],
        images[-1],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
    )
    k = (
        int(ts_index)
        if (ts_index is not None and 0 <= int(ts_index) < len(images))
        else len(images) // 2
    )
    ts_core_r, _ = _pair_overlay_metrics(
        images[0],
        images[k],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
        compute_ads_hop=False,
    )
    ts_core_p, _ = _pair_overlay_metrics(
        images[k],
        images[-1],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
        compute_ads_hop=False,
    )
    ts_core_rms = float(max(ts_core_r, ts_core_p))

    mode_vec: np.ndarray | None = None
    if lowest_mode_cartesian is not None:
        arr = np.asarray(lowest_mode_cartesian, dtype=float)
        if arr.shape == (n_total, 3) and np.all(np.isfinite(arr)):
            mode_vec = arr
    if mode_vec is None and 0 < k < len(images) - 1:
        tau = _central_band_tangent(
            images, k, use_mic=bool(use_mic), n_slab=n_slab_i
        ).copy()
        fixed_mask = _fixed_atom_mask(images[k])
        if n_slab_i > 0:
            fixed_mask[: min(n_slab_i, n_total)] = True
        if np.any(fixed_mask):
            tau[fixed_mask] = 0.0
        mode_vec = tau

    ts_mode_core_weight: float | None = None
    ts_mode_adsorbate_weight: float | None = None
    core_slice = slice(n_slab_i, n_slab_i + n_core)
    ads_slice = slice(n_slab_i + n_core, n_slab_i + n_core + n_ads)
    if mode_vec is not None:
        core_sq = (
            0.0
            if freeze_core_geometry
            else float(np.sum(mode_vec[core_slice] * mode_vec[core_slice]))
        )
        ads_sq = float(np.sum(mode_vec[ads_slice] * mode_vec[ads_slice]))
        denom = core_sq + ads_sq
        if denom > 1e-15:
            ts_mode_core_weight = float(core_sq / denom)
            ts_mode_adsorbate_weight = float(ads_sq / denom)
        elif freeze_core_geometry:
            ts_mode_core_weight = 0.0
            ts_mode_adsorbate_weight = 1.0

    eff_target = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        param_name="ts_target_mode",
    )
    surface_aware = n_slab_i > 0 or _requires_surface_pbc_alignment(
        images[0], n_slab=n_slab_i
    )
    max_core_excursion = max(endpoint_core_rms, ts_core_rms)

    all_syms = images[0].get_chemical_symbols()
    core_syms = all_syms[core_slice]
    ads_syms = all_syms[ads_slice]
    _r_cmin, default_reposition_core_cap, default_reposition_ads_floor, _r_amax = (
        resolve_pair_selection_gates(
            surface_aware=surface_aware,
            adsorbate_aware=True,
            target_mode="adsorbate_repositioning",
            freeze_core_geometry=freeze_core_geometry,
            core_symbols=core_syms,
            adsorbate_symbols=ads_syms,
            pair_core_rms_max="auto",
            pair_ads_hop_min="auto",
        )
    )
    default_restructure_core_floor, *_ = resolve_pair_selection_gates(
        surface_aware=surface_aware,
        adsorbate_aware=True,
        target_mode="nanoparticle_restructuring",
        freeze_core_geometry=False,
        core_symbols=core_syms,
        adsorbate_symbols=ads_syms,
        pair_core_rms_min="auto",
    )
    if (
        default_reposition_core_cap is None
        or default_reposition_ads_floor is None
        or default_restructure_core_floor is None
    ):
        raise SCGORuntimeError(
            "Auto pair-selection gate resolution returned None for cluster-adsorbate mechanism defaults"
        )

    _cmin_eff, cmax_eff, amin_eff, amax_eff = resolve_pair_selection_gates(
        surface_aware=surface_aware,
        adsorbate_aware=True,
        target_mode=eff_target,
        freeze_core_geometry=freeze_core_geometry,
        core_symbols=core_syms,
        adsorbate_symbols=ads_syms,
        pair_core_rms_min=pair_core_rms_min,
        pair_core_rms_max=pair_core_rms_max,
        pair_ads_hop_min=pair_ads_hop_min,
        pair_ads_hop_max=pair_ads_hop_max,
    )
    reposition_core_cap = (
        float(cmax_eff)
        if (eff_target == "adsorbate_repositioning" and cmax_eff is not None)
        else float(default_reposition_core_cap)
    )
    reposition_ads_floor = (
        float(amin_eff)
        if (eff_target == "adsorbate_repositioning" and amin_eff is not None)
        else float(default_reposition_ads_floor * 0.80)
    )
    reposition_ads_ceiling = (
        float(amax_eff)
        if (eff_target == "adsorbate_repositioning" and amax_eff is not None)
        else None
    )
    restructure_core_floor = (
        float(_cmin_eff)
        if (eff_target == "nanoparticle_restructuring" and _cmin_eff is not None)
        else float(default_restructure_core_floor)
    )

    ads_weight_ok = ts_mode_adsorbate_weight is None or ts_mode_adsorbate_weight >= 0.50
    core_weight_ok = ts_mode_core_weight is None or ts_mode_core_weight >= 0.20

    is_reposition = (
        max_core_excursion <= reposition_core_cap
        and endpoint_ads_hop >= reposition_ads_floor
        and (
            reposition_ads_ceiling is None or endpoint_ads_hop <= reposition_ads_ceiling
        )
        and ads_weight_ok
    )
    is_restructure = max_core_excursion >= restructure_core_floor and core_weight_ok
    if is_reposition and is_restructure:
        if ts_mode_core_weight is not None and ts_mode_core_weight >= 0.40:
            ts_mechanism = "nanoparticle_restructuring"
        else:
            ts_mechanism = "adsorbate_repositioning"
    elif is_reposition:
        ts_mechanism = "adsorbate_repositioning"
    elif is_restructure:
        ts_mechanism = "nanoparticle_restructuring"
    else:
        ts_mechanism = "coupled"

    target_ok = eff_target == "any" or ts_mechanism == eff_target
    target_error: str | None = None
    if not target_ok:
        w_core_str = (
            f"{ts_mode_core_weight:.3f}" if ts_mode_core_weight is not None else "n/a"
        )
        w_ads_str = (
            f"{ts_mode_adsorbate_weight:.3f}"
            if ts_mode_adsorbate_weight is not None
            else "n/a"
        )
        target_error = (
            f"TS mechanism {ts_mechanism!r} does not match requested "
            f"ts_target_mode={eff_target!r} "
            f"(endpoint_core_rms={endpoint_core_rms:.3f} A, "
            f"ts_core_rms={ts_core_rms:.3f} A, "
            f"endpoint_ads_hop={endpoint_ads_hop:.3f} A, "
            f"ts_mode_core_weight={w_core_str}, "
            f"ts_mode_adsorbate_weight={w_ads_str})"
        )

    return {
        "ts_mechanism": ts_mechanism,
        "endpoint_core_rms": float(endpoint_core_rms),
        "endpoint_ads_hop": float(endpoint_ads_hop),
        "ts_core_rms": float(ts_core_rms),
        "ts_mode_core_weight": ts_mode_core_weight,
        "ts_mode_adsorbate_weight": ts_mode_adsorbate_weight,
        "target_ok": target_ok,
        "target_error": target_error,
    }


def _finalize_neb_result(
    result: dict[str, Any],
    images: list[Atoms],
    *,
    logger: Any | None = None,
    neb_cfg: NebRunConfig | None = None,
    max_spurious_barrier: float | None | _Unset = _UNSET,
    n_slab: int | _Unset = _UNSET,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None
    | _Unset = _UNSET,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]] | None = None,
    hessian_fn: Callable[[Atoms], np.ndarray | None] | None = None,
    system_type: SystemType | None | _Unset = _UNSET,
    n_core_mobile: int | None | _Unset = _UNSET,
    n_adsorbate_mobile: int | None | _Unset = _UNSET,
    use_mic: bool | _Unset = _UNSET,
    max_lattice_shift: int | _Unset = _UNSET,
    ts_target_mode: str | None | _Unset = _UNSET,
    freeze_core_geometry: bool | _Unset = _UNSET,
    pair_core_rms_min: float | str | None | _Unset = _UNSET,
    pair_core_rms_max: float | str | None | _Unset = _UNSET,
    pair_ads_hop_min: float | str | None | _Unset = _UNSET,
    pair_ads_hop_max: float | str | None | _Unset = _UNSET,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
) -> None:
    """Populate ``result`` with TS / endpoint geometry, energies, and barriers.

    Mutates ``result`` in place. Computes barriers consistently from the band
    endpoint energies ``band_energies[0]`` and ``band_energies[-1]`` when finite.
    Bands with non-finite energies, endpoint maxima, or barriers above
    :data:`MAX_SPURIOUS_NEB_BARRIER_EV` are marked failed.

    Always writes ``fidelity_single_step`` and ``fidelity_energy_at_bond_change``
    (diagnostic; never used for ``status``). Optionally writes
    ``n_imaginary_modes`` when ``force_fn`` is provided and the band succeeds
    with a small mobile set.

    Raises:
        SCGORuntimeError: If an endpoint energy is missing, or if no image energy
            could be read.
    """

    def _opt(val: Any, attr: str, default: Any) -> Any:
        if not isinstance(val, _Unset):
            return val
        return getattr(neb_cfg, attr) if neb_cfg is not None else default

    eff_max_spurious_barrier: float | None = _opt(
        max_spurious_barrier, "neb_max_spurious_barrier", MAX_SPURIOUS_NEB_BARRIER_EV
    )
    eff_n_slab = int(_opt(n_slab, "n_slab", 0))
    eff_connectivity_factor: (
        ConnectivityFactorInput | NormalizedConnectivityFactor | None
    ) = _opt(connectivity_factor, "connectivity_factor", None)
    eff_system_type: SystemType | None = _opt(system_type, "system_type", None)
    eff_n_core_mobile: int | None = _opt(n_core_mobile, "n_core_mobile", None)
    eff_n_adsorbate_mobile: int | None = _opt(
        n_adsorbate_mobile, "n_adsorbate_mobile", None
    )
    eff_use_mic = bool(_opt(use_mic, "neb_interpolation_mic", False))
    eff_max_lattice_shift = int(
        _opt(max_lattice_shift, "neb_surface_max_lattice_shift", 1)
    )
    eff_ts_target_mode: str | None = _opt(ts_target_mode, "ts_target_mode", "any")
    eff_freeze_core_geometry = bool(
        _opt(freeze_core_geometry, "freeze_core_geometry", False)
    )
    eff_pair_core_rms_min: float | str | None = _opt(
        pair_core_rms_min, "pair_core_rms_min", None
    )
    eff_pair_core_rms_max: float | str | None = _opt(
        pair_core_rms_max, "pair_core_rms_max", None
    )
    eff_pair_ads_hop_min: float | str | None = _opt(
        pair_ads_hop_min, "pair_ads_hop_min", None
    )
    eff_pair_ads_hop_max: float | str | None = _opt(
        pair_ads_hop_max, "pair_ads_hop_max", None
    )
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )

    pair_id = result.get("pair_id")

    react = images[0].copy()
    prod = images[-1].copy()
    _detach_calc(react)
    _detach_calc(prod)
    result["reactant_structure"] = react
    result["product_structure"] = prod

    band_energies: list[float] = [
        float(_image_potential_energy(atoms)) for atoms in images
    ]

    if not all(np.isfinite(band_energies)):
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"Non-finite band energy encountered after NEB for pair {pair_id}"
        )
        result["fidelity_single_step"] = None
        result["fidelity_energy_at_bond_change"] = None
        result["n_imaginary_modes"] = None
        result["saddle_verified"] = False
        result["ts_imaginary_freq_cm"] = None
        result["ts_mode_tangent_overlap"] = None
        for key in TS_MECHANISM_KEYS:
            result[key] = None
        return

    if result.get("reactant_energy") is None or result.get("product_energy") is None:
        raise SCGORuntimeError(
            f"Missing endpoint energies after NEB for pair {pair_id}: "
            f"reactant={result.get('reactant_energy')}, product={result.get('product_energy')}"
        )

    # Use band endpoint energies consistently so TS and endpoint energies come
    # from the same calculator/precision (avoiding float64-GO vs float32-NEB drift).
    reactant_energy = float(band_energies[0])
    product_energy = float(band_energies[-1])
    result["reactant_energy"] = reactant_energy
    result["product_energy"] = product_energy

    max_energy_idx = int(np.argmax(band_energies))
    ts_energy = float(band_energies[max_energy_idx])
    ts_atoms = images[max_energy_idx]
    barrier_height = ts_energy - min(reactant_energy, product_energy)

    ts_copy = deepcopy(ts_atoms)
    _detach_calc(ts_copy)
    result["transition_state"] = ts_copy
    result["ts_energy"] = ts_energy
    result["ts_image_index"] = int(max_energy_idx)
    result["barrier_height"] = barrier_height
    result["barrier_forward"] = ts_energy - reactant_energy
    result["barrier_reverse"] = ts_energy - product_energy

    endpoint_ts = max_energy_idx == 0 or max_energy_idx == len(images) - 1
    # Match pre-NEB IDPP gate: absurd barriers are discontinuous / unphysical.
    max_final_barrier = eff_max_spurious_barrier
    if endpoint_ts:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"Highest-energy image is an endpoint (image {max_energy_idx}); "
            "no interior saddle found"
        )
        if logger is not None:
            logger.debug(
                "NEB highest-energy image is an endpoint for pair %s (image %d) "
                "— marking as non-converged",
                pair_id,
                max_energy_idx,
            )
    elif max_final_barrier is not None and barrier_height > max_final_barrier:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"NEB barrier {barrier_height:.3f} eV exceeds "
            f"neb_max_spurious_barrier={max_final_barrier:.3f} eV "
            "(likely discontinuous path)"
        )
        if logger is not None:
            logger.debug(
                "NEB barrier too high for pair %s (%.3f eV) — marking as failed",
                pair_id,
                barrier_height,
            )
    else:
        result["status"] = "success" if result.get("neb_converged") else "failed"

    single_step, energy_at_bond = classify_band(
        images,
        band_energies,
        n_slab=eff_n_slab,
        connectivity_factor=eff_connectivity_factor,
    )
    result["fidelity_single_step"] = single_step
    result["fidelity_energy_at_bond_change"] = energy_at_bond
    result["n_imaginary_modes"] = None
    result["saddle_verified"] = False
    result["ts_imaginary_freq_cm"] = None
    result["ts_mode_tangent_overlap"] = None

    mobile_idx = _mobile_hessian_indices(ts_atoms, n_slab=eff_n_slab)
    n_mobile = len(mobile_idx)
    lowest_mode_cart: np.ndarray | None = None
    hessian_skip_reason: str | None = None
    if result.get("status") == "success" and n_mobile > 0:
        try:
            hess: np.ndarray | None = None
            if hessian_fn is not None:
                try:
                    hess = hessian_fn(ts_atoms)
                except (SCGOConfigurationError, SCGOValidationError):
                    raise
                except (
                    NotImplementedError,
                    SCGONotImplementedError,
                ) as h_exc:  # fall back to FD
                    hessian_skip_reason = f"Hessian evaluation unavailable: {type(h_exc).__name__}: {h_exc}"
                    if logger is not None:
                        log_fn = (
                            logger.warning
                            if (eff_require_first_order_saddle and force_fn is None)
                            else logger.debug
                        )
                        log_fn(
                            "Analytical Hessian unavailable for pair %s (%s); "
                            "falling back to finite differences if within cap",
                            pair_id,
                            h_exc,
                        )
                except _UNEXPECTED_PAIR_ERRORS as h_exc:  # fall back to FD
                    if is_cuda_oom_error(h_exc):
                        release_gpu_memory(logger=logger)
                    hessian_skip_reason = (
                        f"Hessian evaluation failed: {type(h_exc).__name__}: {h_exc}"
                    )
                    if logger is not None:
                        logger.warning(
                            "Analytical Hessian failed for pair %s (%s: %s); "
                            "falling back to finite differences if within cap",
                            pair_id,
                            type(h_exc).__name__,
                            h_exc,
                        )
            has_fix_bonds = any(
                isinstance(c, FixBondLengths) for c in ts_atoms.constraints
            )
            base_forces: np.ndarray | None = None
            if hess is None and force_fn is not None:
                if eff_hessian_max_mobile is None or n_mobile <= eff_hessian_max_mobile:
                    hessian_skip_reason = None
                    ffn = force_fn
                    if has_fix_bonds:

                        def _fused_force_fn(disp_imgs: list[Atoms]) -> list[np.ndarray]:
                            nonlocal base_forces
                            all_forces = ffn([ts_atoms, *disp_imgs])
                            base_forces = all_forces[0]
                            return all_forces[1:]

                        hess = finite_difference_hessian(
                            ts_atoms, _fused_force_fn, n_slab=eff_n_slab
                        )
                    else:
                        hess = finite_difference_hessian(
                            ts_atoms, ffn, n_slab=eff_n_slab
                        )
                else:
                    hessian_skip_reason = (
                        f"n_mobile={n_mobile} exceeds "
                        f"hessian_max_mobile={eff_hessian_max_mobile} "
                        "(no analytical Hessian available)"
                    )
                    if logger is not None:
                        logger.warning(
                            "Skipping FD Hessian for pair %s: %s",
                            pair_id,
                            hessian_skip_reason,
                        )
            if hess is not None:
                if has_fix_bonds and base_forces is None and force_fn is not None:
                    base_forces = force_fn([ts_atoms])[0]
                spec = constrained_vibrational_spectrum(
                    ts_atoms,
                    hess,
                    forces=base_forces,
                    n_slab=eff_n_slab,
                    band_images=images,
                    ts_index=max_energy_idx,
                )
                result["n_imaginary_modes"] = spec["n_imaginary_modes"]
                result["ts_imaginary_freq_cm"] = spec["ts_imaginary_freq_cm"]
                result["ts_mode_tangent_overlap"] = spec["ts_mode_tangent_overlap"]
                lowest_mode_cart = spec.get("lowest_mode_cartesian")
        except (SCGOConfigurationError, SCGOValidationError):
            raise
        except _HESSIAN_RECOVERABLE_ERRORS as exc:
            if is_cuda_oom_error(exc):
                release_gpu_memory(logger=logger)
            hessian_skip_reason = (
                f"Hessian evaluation failed: {type(exc).__name__}: {exc}"
            )
            if logger is not None:
                log_fn = (
                    logger.warning if eff_require_first_order_saddle else logger.debug
                )
                log_fn(
                    "Imaginary-mode count failed for pair %s: %s",
                    pair_id,
                    exc,
                )

    result["saddle_verified"] = is_verified_first_order_saddle(result)
    if (
        eff_require_first_order_saddle
        and result.get("status") == "success"
        and not result["saddle_verified"]
    ):
        n_imag = result.get("n_imaginary_modes")
        if isinstance(n_imag, (int, np.integer)) and not isinstance(n_imag, bool):
            n_imag_i = int(n_imag)
            kind = (
                "local minimum / flat plateau"
                if n_imag_i == 0
                else f"higher-order saddle (order {n_imag_i})"
            )
            result["status"] = "failed"
            result["neb_converged"] = False
            result["error"] = (
                "Stationary point rejected by saddle-order gate: "
                f"n_imaginary_modes={n_imag_i} ({kind}); expected 1 for a first-order saddle"
            )
            if logger is not None:
                logger.debug(
                    "Saddle-order gate rejected pair %s: %s",
                    pair_id,
                    result["error"],
                )
        elif hessian_fn is not None or force_fn is not None:
            reason = (
                "no mobile atoms for Hessian evaluation"
                if n_mobile == 0
                else (hessian_skip_reason or "Hessian unavailable")
            )
            result["status"] = "failed"
            result["neb_converged"] = False
            result["error"] = (
                "Stationary point rejected by saddle-order gate: "
                f"imaginary modes could not be verified "
                f"({reason}); "
                "pass require_first_order_saddle=False or raise "
                "hessian_max_mobile to override"
            )
            if logger is not None:
                logger.warning(
                    "Saddle-order gate rejected pair %s: %s",
                    pair_id,
                    result["error"],
                )

    mech = classify_cluster_adsorbate_ts_mechanism(
        images,
        ts_index=max_energy_idx,
        lowest_mode_cartesian=lowest_mode_cart,
        system_type=eff_system_type,
        n_slab=eff_n_slab,
        n_core_mobile=eff_n_core_mobile,
        n_adsorbate_mobile=eff_n_adsorbate_mobile,
        use_mic=eff_use_mic,
        max_lattice_shift=eff_max_lattice_shift,
        ts_target_mode=eff_ts_target_mode,
        freeze_core_geometry=eff_freeze_core_geometry,
        pair_core_rms_min=eff_pair_core_rms_min,
        pair_core_rms_max=eff_pair_core_rms_max,
        pair_ads_hop_min=eff_pair_ads_hop_min,
        pair_ads_hop_max=eff_pair_ads_hop_max,
    )
    for key in TS_MECHANISM_KEYS:
        result[key] = mech[key]
    if result.get("status") == "success" and not mech["target_ok"]:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = mech["target_error"]
        if logger is not None:
            logger.debug(
                "TS mechanism gate rejected pair %s: %s",
                pair_id,
                mech["target_error"],
            )


class _ConstrainedNEB(NEB):
    """ASE ``NEB`` subclass projecting total NEB forces through image constraints.

    Stock ASE ``NEB.get_forces()`` adds spring and climbing-image terms after
    per-image ``img.get_forces()`` without re-projecting through holonomic
    constraints (such as ``FixBondLengths`` on a rotating rigid adsorbate),
    leaving nonzero secant force components along frozen bonds that stall
    ``fmax`` convergence.
    """

    def get_forces(self) -> np.ndarray:
        forces = np.asarray(super().get_forces(), dtype=float)
        interior = self.images[1:-1]
        if not interior or not any(img.constraints for img in interior):
            return forces
        forces = forces.copy()
        n_atoms = len(self.images[0])
        for idx, img in enumerate(interior):
            if not img.constraints:
                continue
            sl = slice(idx * n_atoms, (idx + 1) * n_atoms)
            img_forces = forces[sl]
            for con in img.constraints:
                con.adjust_forces(img, img_forces)
            forces[sl] = img_forces
        self.forces = forces
        return forces


def find_transition_state(
    atoms1: Atoms,
    atoms2: Atoms,
    calculator: Calculator | None,
    output_dir: str,
    pair_id: str,
    rng: np.random.Generator | None = None,
    n_images: int | str = 3,
    spring_constant: float | str = 0.1,
    optimizer: type[Optimizer] = FIRE,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    neb_steps: int | str = 500,
    trajectory: str | None = None,
    verbosity: int = 1,
    use_torchsim: bool = False,
    torchsim_params: dict[str, Any] | None = None,
    climb: bool = False,
    interpolation_method: str = "idpp",
    align_endpoints: bool = True,
    perturb_sigma: float = 0.0,
    neb_interpolation_mic: bool = False,
    neb_tangent_method: str = DEFAULT_NEB_TANGENT_METHOD,
    system_type: SystemType | None = None,
    write_timing_json: bool = False,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    max_endpoint_mismatch: float | str | None = None,
    neb_prescreen_clash_distance: float = CLASH_HARD_CAP_FACTOR,
    min_saddle_prominence: float | None = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    neb_max_spurious_barrier: float | None = MAX_SPURIOUS_NEB_BARRIER_EV,
    neb_interpolation_bond_tolerance_a: float | None = None,
    neb_surface_cell_remap: bool = True,
    neb_surface_max_lattice_shift: int = 1,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None = None,
    pair_core_rms_max: float | str | None = None,
    pair_ads_hop_min: float | str | None = None,
    pair_ads_hop_max: float | str | None = None,
    relaxer: Any | None = None,
    neb_cfg: NebRunConfig | None = None,
    prebuilt_images: list[Atoms] | None = None,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
) -> dict[str, Any]:
    """Run NEB to locate a transition state between two structures.

    Args:
        neb_interpolation_mic: Forwarded to :func:`interpolate_path` as ``mic``.
            Use ``True`` for periodic cells (e.g. slabs); default ``False`` for
            isolated clusters.
        neb_tangent_method: ASE NEB tangent method (``ase.mep.neb.NEB`` ``method``
            argument). Default ``improvedtangent`` matches ASE recommendations.
        n_slab: Blockwise alignment: slab length (default 0).
        n_core_mobile: Mobile core count (with ``n_adsorbate_mobile`` for blockwise NEB).
        n_adsorbate_mobile: Mobile adsorbate fragment count.
        adsorbate_fragment_lengths: Optional per-fragment lengths for adsorbate matching.
        max_endpoint_mismatch: Optional Å gate for post-alignment path quality.
        neb_surface_cell_remap: Enable in-plane lattice-image search (surface).
        neb_surface_max_lattice_shift: Max integer cell index searched in-plane
            during remap (default ``1``).
        prebuilt_images: Optional IDPP-screen band (with cached SinglePoint forces).
            When provided, interpolation is skipped and a second energy screen is
            skipped when every image already has forces.

    Returns:
        A summary dict with TS geometry, energies and convergence status.
    """
    # Resolve effective parameters. A NebRunConfig (used by both runners)
    # wins for the geometry/validation knobs; torchsim_params and system_type
    # are only taken from it when the explicit arguments are None (preserves
    # the explicit-kwargs call sites used by tests).
    if neb_cfg is not None:
        n_images = neb_cfg.neb_n_images
        spring_constant = neb_cfg.neb_spring_constant
        fmax = neb_cfg.neb_fmax
        neb_steps = neb_cfg.neb_steps
        climb = neb_cfg.neb_climb
        interpolation_method = neb_cfg.neb_interpolation_method
        align_endpoints = neb_cfg.neb_align_endpoints
        perturb_sigma = neb_cfg.neb_perturb_sigma
        neb_interpolation_mic = neb_cfg.neb_interpolation_mic
        neb_tangent_method = neb_cfg.neb_tangent_method
        n_slab = neb_cfg.n_slab
        n_core_mobile = neb_cfg.n_core_mobile
        n_adsorbate_mobile = neb_cfg.n_adsorbate_mobile
        adsorbate_fragment_lengths = neb_cfg.adsorbate_fragment_lengths
        max_endpoint_mismatch = neb_cfg.max_endpoint_mismatch
        neb_prescreen_clash_distance = neb_cfg.neb_prescreen_clash_distance
        min_saddle_prominence = neb_cfg.min_saddle_prominence
        neb_max_spurious_barrier = neb_cfg.neb_max_spurious_barrier
        neb_interpolation_bond_tolerance_a = neb_cfg.neb_interpolation_bond_tolerance_a
        neb_surface_cell_remap = neb_cfg.neb_surface_cell_remap
        neb_surface_max_lattice_shift = neb_cfg.neb_surface_max_lattice_shift
        connectivity_factor = neb_cfg.connectivity_factor
        ts_target_mode = neb_cfg.ts_target_mode
        freeze_core_geometry = neb_cfg.freeze_core_geometry
        pair_core_rms_min = neb_cfg.pair_core_rms_min
        pair_core_rms_max = neb_cfg.pair_core_rms_max
        pair_ads_hop_min = neb_cfg.pair_ads_hop_min
        pair_ads_hop_max = neb_cfg.pair_ads_hop_max
        if system_type is None:
            system_type = neb_cfg.system_type
        if torchsim_params is None:
            torchsim_params = neb_cfg.torchsim_params
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )

    pair_id = _validate_safe_id(pair_id, "pair_id")
    validate_atoms(atoms1)
    validate_atoms(atoms2)

    if use_torchsim:
        if is_uma_like_calculator(calculator):
            require_torchsim_fairchem()
        elif is_upet_like_calculator(calculator):
            require_torchsim_upet()
        else:
            require_torchsim()
    else:
        validate_calculator_attached(atoms1, "NEB reactant")
        validate_calculator_attached(atoms2, "NEB product")

    _validate_neb_endpoint_species(
        atoms1,
        atoms2,
        require_same_order=(not align_endpoints and prebuilt_images is None),
    )

    if trajectory is None:
        trajectory = os.path.join(output_dir, f"neb_{pair_id}.traj")

    # Extract initial energies (safe for TorchSim where atoms have no calculator).
    reactant_energy = extract_energy_from_atoms(atoms1)
    product_energy = extract_energy_from_atoms(atoms2)
    frozen_prod_e = atoms2.info.get("scgo_frozen_core_product_energy")
    if frozen_prod_e is None and prebuilt_images:
        frozen_prod_e = prebuilt_images[-1].info.get("scgo_frozen_core_product_energy")
    if frozen_prod_e is not None:
        product_energy = float(frozen_prod_e)

    # For ASE NEB we require explicit endpoint energies; for TorchSim the
    # relaxer computes them below.
    if not use_torchsim:
        if reactant_energy is None:
            raise SCGOValidationError(
                f"Cannot extract energy from reactant atoms for pair {pair_id}"
            )
        if product_energy is None:
            raise SCGOValidationError(
                f"Cannot extract energy from product atoms for pair {pair_id}"
            )

    log_debug_v(
        logger,
        "Finding transition state for pair %s",
        pair_id,
        verbosity=verbosity,
    )
    if reactant_energy is not None:
        log_debug_v(
            logger,
            "  Reactant energy: %.6f eV",
            reactant_energy,
            verbosity=verbosity,
        )
    if product_energy is not None:
        log_debug_v(
            logger,
            "  Product energy: %.6f eV",
            product_energy,
            verbosity=verbosity,
        )

    result = make_ts_result(
        pair_id=pair_id,
        n_images=n_images,
        spring_constant=spring_constant,
        use_torchsim=use_torchsim,
        fmax=fmax,
        neb_steps=neb_steps,
        interpolation_method=interpolation_method,
        climb=climb,
        align_endpoints=align_endpoints,
        perturb_sigma=perturb_sigma,
        neb_interpolation_mic=neb_interpolation_mic,
        neb_tangent_method=neb_tangent_method,
        reactant_energy=reactant_energy,
        product_energy=product_energy,
    )
    result["ts_target_mode"] = normalize_cluster_adsorbate_target_mode(
        ts_target_mode, param_name="ts_target_mode"
    )
    result["freeze_core_geometry"] = bool(freeze_core_geometry)

    t_wall0: float | None = None
    neb_opt = 0.0
    try:
        t_wall0 = perf_counter()
        if np.array_equal(atoms1.numbers, atoms2.numbers) and np.allclose(
            atoms1.get_positions(), atoms2.get_positions(), atol=1e-8
        ):
            raise SCGOValidationError(
                f"Endpoints are identical for pair {pair_id}; no interior TS"
            )

        log_debug_v(
            logger,
            "Generating initial path with %s interpolation",
            interpolation_method,
            verbosity=verbosity,
        )
        # Keep interpolation unconstrained; constraints are applied during NEB.
        geom_already_verified = False
        if prebuilt_images is not None:
            images = list(prebuilt_images)
            geom_already_verified = bool(
                images and images[-1].info.get("scgo_band_geom_verified")
            )
            if not geom_already_verified:
                apply_endpoint_constraints_to_band(images, atoms1, atoms2)
        else:
            images = interpolate_path(
                atoms1,
                atoms2,
                n_images=n_images,
                method=interpolation_method,
                mic=neb_interpolation_mic,
                align_endpoints=align_endpoints,
                perturb_sigma=perturb_sigma,
                rng=rng,
                system_type=system_type,
                n_slab=n_slab,
                n_core_mobile=n_core_mobile,
                n_adsorbate_mobile=n_adsorbate_mobile,
                adsorbate_fragment_lengths=adsorbate_fragment_lengths,
                neb_surface_cell_remap=neb_surface_cell_remap,
                neb_surface_max_lattice_shift=neb_surface_max_lattice_shift,
                neb_interpolation_bond_tolerance_a=neb_interpolation_bond_tolerance_a,
                connectivity_factor=connectivity_factor,
                allow_symmetry_copies=not bool(freeze_core_geometry),
                freeze_core_geometry=bool(freeze_core_geometry),
                verbosity=verbosity,
            )
        if not geom_already_verified:
            validate_initial_neb_path(
                images,
                n_slab=n_slab,
                mic=neb_interpolation_mic,
                max_endpoint_mismatch=max_endpoint_mismatch,
                clash_distance=neb_prescreen_clash_distance,
                system_type=system_type,
                n_core_mobile=n_core_mobile,
                ts_target_mode=ts_target_mode,
                freeze_core_geometry=bool(freeze_core_geometry),
                pair_ads_hop_max=pair_ads_hop_max,
            )
        energy_already_verified = bool(
            images and images[-1].info.get("scgo_band_energy_verified")
        )
        resolved_n_imgs, resolved_k, resolved_steps = resolve_neb_band_params(
            images[0],
            images[-1],
            neb_n_images=len(images) - 2,
            neb_spring_constant=spring_constant,
            neb_steps=neb_steps,
            system_type=system_type,
            n_slab=n_slab,
            fmax=fmax,
            mic=bool(
                neb_interpolation_mic
                and not images[-1].info.get("scgo_moiety_breaks_mic")
            ),
        )
        n_images = resolved_n_imgs
        spring_constant = resolved_k
        neb_steps = resolved_steps
        result["n_images"] = n_images
        result["spring_constant"] = spring_constant
        result["neb_steps"] = neb_steps

        hessian_budget = (
            neb_cfg.parallel_neb_max_batch_atoms if neb_cfg is not None else None
        )
        final_images: list[Atoms]
        final_fmax: float | None
        steps_taken: int
        force_calls: int | None = None
        band_unusable = False
        unusable_reason: str | None = None
        band_runtime_failure = False
        neb_converged = False

        if use_torchsim:
            ts_relaxer = relaxer
            if ts_relaxer is None:
                ts_relaxer = build_ts_torchsim_relaxer(
                    torchsim_params=torchsim_params,
                    neb_steps=neb_steps,
                    parallel_neb_max_batch_atoms=hessian_budget,
                )

            used_sym_copy = bool(images[-1].info.get("scgo_symmetry_copy"))
            prescreen_energy = should_prescreen_neb_energy_profile(
                max_endpoint_mismatch,
                min_saddle_prominence,
                neb_max_spurious_barrier,
            )
            band_energies: list[float] | None = None
            if prescreen_energy:
                band_energies = (
                    [float(_image_potential_energy(img)) for img in images]
                    if all(_image_has_cached_forces(img) for img in images)
                    else evaluate_neb_image_energies(images, ts_relaxer)
                )
                result["reactant_energy"] = float(band_energies[0])
                result["product_energy"] = float(band_energies[-1])
            else:
                ep_needed: list[Atoms] = []
                if result.get("reactant_energy") is None:
                    ep_needed.append(images[0])
                if (used_sym_copy and not energy_already_verified) or result.get(
                    "product_energy"
                ) is None:
                    ep_needed.append(images[-1])
                if ep_needed:
                    evaluate_neb_image_energies(ep_needed, ts_relaxer)
                    if images[0] in ep_needed:
                        result["reactant_energy"] = float(
                            _image_potential_energy(images[0])
                        )
                    if images[-1] in ep_needed:
                        result["product_energy"] = float(
                            _image_potential_energy(images[-1])
                        )

            if not energy_already_verified:
                ensure_symmetry_copy_energy(
                    result.get("product_energy"),
                    product_energy,
                    used_symmetry_copy=used_sym_copy,
                )
                if band_energies is not None:
                    validate_initial_neb_energy_profile(
                        band_energies,
                        reference_reactant_energy=reactant_energy,
                        reference_product_energy=product_energy,
                        min_saddle_prominence=min_saddle_prominence,
                        max_spurious_barrier=neb_max_spurious_barrier,
                    )

            log_debug_v(
                logger,
                "Using TorchSim native batched NEB (climb=%s)",
                climb,
                verbosity=verbosity,
            )

            steps_budget = int(neb_steps)
            use_two_stage = neb_uses_two_stage_climb(
                climb,
                steps_budget,
                initial_energies=band_energies,
                min_interior_barrier=neb_two_stage_barrier_floor(n_adsorbate_mobile),
            )
            t_neb0 = perf_counter()
            [neb_out] = ts_relaxer.relax_neb_bands(
                [images],
                fmax=float(fmax),
                max_steps=steps_budget,
                spring_constant=float(spring_constant),
                climb=bool(climb),
                two_stage=use_two_stage,
                max_batch_atoms=hessian_budget,
            )
            release_gpu_memory(logger=logger)
            neb_opt = perf_counter() - t_neb0
            final_images = neb_out.images
            final_fmax = neb_out.final_fmax
            steps_taken = int(neb_out.steps_taken)
            force_calls = int(neb_out.force_calls)
            if neb_out.error:
                result["error"] = neb_out.error
            band_unusable, unusable_reason, band_runtime_failure = (
                _is_torchsim_band_unusable(neb_out)
            )
            neb_converged = False if band_unusable else bool(neb_out.converged)
        else:
            if calculator is None:
                raise SCGOValidationError("Calculator required when use_torchsim=False")
            # InnerDelegatingCalculator wraps one stateful MLIP inner calculator,
            # so serial ASE NEB must declare allow_shared_calculator=True rather
            # than shallow-copying wrappers around the same _inner instance.
            shared_calc = isinstance(calculator, InnerDelegatingCalculator)
            for img in images:
                if shared_calc:
                    img.calc = calculator
                else:
                    try:
                        img.calc = deepcopy(calculator)
                    except (TypeError, AttributeError):
                        shared_calc = True
                        img.calc = calculator

            used_sym_copy = bool(images[-1].info.get("scgo_symmetry_copy"))
            band_energies = None
            if should_prescreen_neb_energy_profile(
                max_endpoint_mismatch,
                min_saddle_prominence,
                neb_max_spurious_barrier,
            ):
                if not energy_already_verified:
                    band_energies = evaluate_neb_image_energies_ase(images)
                    ensure_symmetry_copy_energy(
                        band_energies[-1],
                        product_energy,
                        used_symmetry_copy=used_sym_copy,
                    )
                    validate_initial_neb_energy_profile(
                        band_energies,
                        reference_reactant_energy=reactant_energy,
                        reference_product_energy=product_energy,
                        min_saddle_prominence=min_saddle_prominence,
                        max_spurious_barrier=neb_max_spurious_barrier,
                    )
                elif all(_image_has_cached_forces(img) for img in images):
                    band_energies = [
                        float(_image_potential_energy(img)) for img in images
                    ]
            elif used_sym_copy and not energy_already_verified:
                ensure_symmetry_copy_energy(
                    float(images[-1].get_potential_energy()),
                    product_energy,
                    used_symmetry_copy=True,
                )

            steps_budget = int(neb_steps)
            use_two_stage = neb_uses_two_stage_climb(
                climb,
                steps_budget,
                initial_energies=band_energies,
                min_interior_barrier=neb_two_stage_barrier_floor(n_adsorbate_mobile),
            )
            neb = _ConstrainedNEB(
                images,
                k=spring_constant,
                climb=bool(climb) and not use_two_stage,
                method=neb_tangent_method,
                allow_shared_calculator=shared_calc,
            )

            opt_logfile = None if verbosity <= 1 else sys.stdout
            if use_two_stage:
                stage1_cap, stage1_fmax = neb_stage1_schedule(
                    steps_budget, fmax, backend="ase"
                )
            else:
                stage1_cap = steps_budget
                stage1_fmax = float(fmax)

            log_debug_v(
                logger,
                "Starting NEB optimization with %s",
                optimizer.__name__,
                verbosity=verbosity,
            )

            t_neb0 = perf_counter()
            with optimizer(neb, trajectory=trajectory, logfile=opt_logfile) as dyn:  # type: ignore[arg-type]
                dyn.run(fmax=stage1_fmax, steps=stage1_cap)
                steps_taken = int(dyn.nsteps)
            if use_two_stage:
                neb.climb = True
                stage2_steps = neb_stage2_step_budget(steps_budget, steps_taken)
                log_debug_v(
                    logger,
                    "Enabling climbing image for second NEB stage (%d steps)",
                    stage2_steps,
                    verbosity=verbosity,
                )
                stage2_kwargs: dict[str, Any] = {
                    "trajectory": trajectory,
                    "logfile": opt_logfile,
                }
                if trajectory is not None:
                    stage2_kwargs["append_trajectory"] = True
                with optimizer(neb, **stage2_kwargs) as dyn2:  # type: ignore[arg-type]
                    dyn2.run(fmax=fmax, steps=stage2_steps)
                    steps_taken += int(dyn2.nsteps)
            neb_opt = perf_counter() - t_neb0
            final_images = list(neb.images)
            try:
                neb_forces = neb.get_forces()
                final_fmax = neb_max_atom_force(neb_forces)
            except (AttributeError, RuntimeError, ValueError) as exc:
                final_fmax = None
                result["error"] = f"Failed to evaluate final NEB forces: {exc}"
            fmax_is_finite = final_fmax is not None and bool(np.isfinite(final_fmax))
            band_unusable = not fmax_is_finite
            unusable_reason = "non-finite forces" if band_unusable else None
            neb_converged = fmax_is_finite and float(final_fmax) < fmax  # type: ignore[arg-type]

        result["final_fmax"] = final_fmax
        result["neb_converged"] = neb_converged
        result["steps_taken"] = steps_taken

        if band_unusable:
            result["status"] = "failed"
            result["neb_converged"] = False
            if result.get("error") is None:
                if unusable_reason == "non-finite forces":
                    result["error"] = (
                        f"NEB forces are non-finite (final_fmax={final_fmax!r})"
                    )
                else:
                    result["error"] = (
                        f"TorchSim NEB band unusable ({unusable_reason or 'failed'})"
                    )
            if band_runtime_failure:
                result["_unexpected_error"] = RuntimeError(str(result["error"]))
            logger.warning(
                "Skipping NEB finalization for pair %s (%s): %s",
                pair_id,
                unusable_reason or "unusable",
                result["error"],
            )
        else:
            if not result["neb_converged"] and result.get("error") is None:
                result["error"] = (
                    f"NEB did not converge (final_fmax={final_fmax}, fmax={fmax})"
                )

            fmax_str = f"{final_fmax:.6f}" if final_fmax is not None else "None"
            if result["neb_converged"]:
                log_debug_v(
                    logger,
                    "NEB converged in %d steps (final_fmax=%s < %.6f)",
                    result["steps_taken"],
                    fmax_str,
                    fmax,
                    verbosity=verbosity,
                )
            else:
                logger.warning(
                    "NEB not converged after %d steps (final_fmax=%s, target_fmax=%.6f)",
                    result["steps_taken"],
                    fmax_str,
                    fmax,
                )

            _force_fn, _hessian_fn = _make_neb_hessian_evaluators(
                relaxer=ts_relaxer if use_torchsim else None,
                calculator=None if use_torchsim else calculator,
            )

            try:
                _finalize_neb_result(
                    result,
                    final_images,
                    logger=logger,
                    max_spurious_barrier=neb_max_spurious_barrier,
                    n_slab=n_slab,
                    connectivity_factor=connectivity_factor,
                    force_fn=_force_fn,
                    hessian_fn=_hessian_fn,
                    system_type=system_type,
                    n_core_mobile=n_core_mobile,
                    n_adsorbate_mobile=n_adsorbate_mobile,
                    use_mic=neb_interpolation_mic,
                    max_lattice_shift=neb_surface_max_lattice_shift,
                    ts_target_mode=ts_target_mode,
                    freeze_core_geometry=bool(freeze_core_geometry),
                    pair_core_rms_min=pair_core_rms_min,
                    pair_core_rms_max=pair_core_rms_max,
                    pair_ads_hop_min=pair_ads_hop_min,
                    pair_ads_hop_max=pair_ads_hop_max,
                    require_first_order_saddle=eff_require_first_order_saddle,
                    hessian_max_mobile=eff_hessian_max_mobile,
                )
            except SCGOValidationError as e:
                result["status"] = "failed"
                result["neb_converged"] = False
                result["error"] = str(e)
                _detach_result_calculators(result)

        if force_calls is not None:
            result["force_calls"] = int(force_calls)

        if result["status"] == "success":
            log_debug_v(
                logger,
                "Transition state found at image %s",
                format_count_of(result["ts_image_index"], len(final_images) - 1),
                verbosity=verbosity,
            )
            log_debug_v(
                logger,
                "  TS energy: %.6f eV",
                result["ts_energy"],
                verbosity=verbosity,
            )
            log_debug_v(
                logger,
                "  Barrier height: %.6f eV",
                result["barrier_height"],
                verbosity=verbosity,
            )
            if use_torchsim:
                log_debug_v(
                    logger,
                    "  GPU-batched force calls: %s",
                    result.get("force_calls"),
                    verbosity=verbosity,
                )

    except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
        raise
    except SCGOValidationError as e:
        result["error"] = str(e)
        result["status"] = "skipped"
        result["neb_converged"] = False
        _detach_result_calculators(result)
    except _UNEXPECTED_PAIR_ERRORS as e:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = str(e)
        result["_unexpected_error"] = e
        if is_cuda_oom_error(e):
            release_gpu_memory(logger=logger)
            log_warning_v(
                logger,
                "Detected CUDA out-of-memory during NEB for pair %s — attempted GPU cleanup",
                pair_id,
                verbosity=verbosity,
            )
        logger.error(
            "Failed to find TS for pair %s: %s: %s",
            pair_id,
            type(e).__name__,
            e,
            exc_info=True,
        )

    if t_wall0 is not None:
        total_s = perf_counter() - t_wall0
        ts_timings: dict[str, Any] = {
            "kind": "neb",
            "total_wall_s": total_s,
            "neb_optimization_s": neb_opt,
            "cpu_non_relax_s": max(0.0, total_s - neb_opt),
        }
        result["timings_s"] = ts_timings
        neb_backend = "neb_torchsim" if use_torchsim else "neb_ase"
        log_timing_summary(logger, neb_backend, ts_timings, verbosity=verbosity)
        if write_timing_json:
            write_timing_file(
                output_dir,
                build_timing_payload(
                    backend=neb_backend,
                    timings_s=ts_timings,
                    extra={"pair_id": pair_id},
                ),
                filename=f"timing_{pair_id}.json",
            )

    return result


_PROVENANCE_KEYS = (
    "system_type",
    "ts_target_mode",
    "freeze_core_geometry",
    "use_torchsim",
    "use_parallel_neb",
    "climb",
    "align_endpoints",
    "perturb_sigma",
    "neb_interpolation_mic",
    "interpolation_method",
    "fmax",
    "neb_steps",
    "minima_indices",
    "minima_provenance",
)


_TS_CONSTRAINT_ROLES: tuple[tuple[str, str], ...] = (
    ("reactant", "reactant_structure"),
    ("product", "product_structure"),
    ("transition_state", "transition_state"),
)


def serialize_ts_constraints_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Serialize FixAtoms / FixBondLengths index lists for TS result structures.

    Additive: only roles with an ``Atoms`` object carrying constraints are
    recorded. Shared by :func:`save_neb_result` and
    :func:`~scgo.ts_search.transition_state_io.save_transition_state_results`.
    """
    out: dict[str, Any] = {}
    for role, key in _TS_CONSTRAINT_ROLES:
        struct = result.get(key)
        if struct is None:
            continue
        lists = extract_constraint_index_lists(struct)
        if lists["fix_atoms_indices"]:
            out[f"{role}_fix_atoms_indices_json"] = lists["fix_atoms_indices"]
        if lists["fix_bond_lengths_pairs"]:
            out[f"{role}_fix_bond_lengths_pairs_json"] = lists["fix_bond_lengths_pairs"]
    return out


def _restore_compatible_constraints_from_minimum(
    target: Any,
    source: Any,
) -> None:
    """Copy compatible FixAtoms/FixBondLengths from an endpoint minimum onto *target*."""
    if not isinstance(target, Atoms) or not isinstance(source, Atoms):
        return
    if len(target) != len(source) or not np.array_equal(target.numbers, source.numbers):
        return
    lists = extract_constraint_index_lists(source)
    if lists["fix_atoms_indices"] or lists["fix_bond_lengths_pairs"]:
        reconstruct_constraints_from_index_lists(
            target,
            fix_atoms_indices=lists["fix_atoms_indices"] or None,
            fix_bond_lengths_pairs=lists["fix_bond_lengths_pairs"] or None,
        )


def _load_completed_neb_result_with_meta(
    output_dir: str | os.PathLike[str],
    pair_id: str,
) -> tuple[dict[str, Any] | None, set[str]]:
    """Load a completed NEB result plus the roles whose metadata carried constraint keys."""
    pair_id = _validate_safe_id(pair_id, "pair_id")
    metadata_path = os.path.join(str(output_dir), f"neb_{pair_id}_metadata.json")
    if not os.path.isfile(metadata_path):
        return None, set()
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None, set()
    if not isinstance(metadata, dict) or metadata.get("status") != "success":
        return None, set()
    if not bool(metadata.get("neb_converged", False)):
        return None, set()

    ts_path = os.path.join(str(output_dir), f"ts_{pair_id}.xyz")
    if not os.path.isfile(ts_path):
        return None, set()
    try:
        transition_state = read(ts_path)
    except (OSError, ValueError, UnknownFileTypeError):
        return None, set()

    use_torchsim = metadata.get("neb_backend") == "torchsim" or bool(
        metadata.get("use_torchsim", False)
    )
    result = make_ts_result(
        pair_id=str(metadata.get("pair_id", pair_id)),
        n_images=int(metadata.get("n_images") or 0),
        spring_constant=float(metadata.get("spring_constant") or 0.0),
        use_torchsim=use_torchsim,
        fmax=float(metadata.get("fmax") or 0.0),
        neb_steps=metadata.get("neb_steps"),
        interpolation_method=str(metadata.get("interpolation_method") or "idpp"),
        climb=bool(metadata.get("climb", False)),
        align_endpoints=bool(metadata.get("align_endpoints", True)),
        perturb_sigma=float(metadata.get("perturb_sigma") or 0.0),
        neb_interpolation_mic=bool(metadata.get("neb_interpolation_mic", False)),
        neb_tangent_method=str(
            metadata.get("neb_tangent_method") or DEFAULT_NEB_TANGENT_METHOD
        ),
        use_parallel_neb=bool(metadata.get("use_parallel_neb", False)),
        reactant_energy=metadata.get("reactant_energy"),
        product_energy=metadata.get("product_energy"),
        error=metadata.get("error"),
    )
    result["status"] = "success"
    result["neb_converged"] = True
    result["ts_energy"] = metadata.get("ts_energy")
    result["ts_image_index"] = metadata.get("ts_image_index")
    result["barrier_height"] = metadata.get("barrier_height")
    barrier_forward = metadata.get("barrier_forward")
    if (
        barrier_forward is None
        and result["ts_energy"] is not None
        and result["reactant_energy"] is not None
    ):
        barrier_forward = float(result["ts_energy"]) - float(result["reactant_energy"])
    barrier_reverse = metadata.get("barrier_reverse")
    if (
        barrier_reverse is None
        and result["ts_energy"] is not None
        and result["product_energy"] is not None
    ):
        barrier_reverse = float(result["ts_energy"]) - float(result["product_energy"])
    result["barrier_forward"] = barrier_forward
    result["barrier_reverse"] = barrier_reverse
    result["fidelity_single_step"] = metadata.get("fidelity_single_step")
    result["fidelity_energy_at_bond_change"] = metadata.get(
        "fidelity_energy_at_bond_change"
    )
    n_imag_loaded = metadata.get("n_imaginary_modes")
    result["n_imaginary_modes"] = n_imag_loaded
    result["saddle_verified"] = is_verified_first_order_saddle(result)
    result["ts_imaginary_freq_cm"] = metadata.get("ts_imaginary_freq_cm")
    result["ts_mode_tangent_overlap"] = metadata.get("ts_mode_tangent_overlap")
    for key in TS_MECHANISM_KEYS:
        result[key] = metadata.get(key)
    result["final_fmax"] = metadata.get("final_fmax")
    result["steps_taken"] = metadata.get("steps_taken")
    result["force_calls"] = metadata.get("force_calls")
    result["resumed"] = True
    result["transition_state"] = transition_state

    for label, key in (
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
    ):
        ep_path = os.path.join(str(output_dir), f"{label}_{pair_id}.xyz")
        if os.path.isfile(ep_path):
            try:
                result[key] = read(ep_path)
            except (OSError, ValueError, UnknownFileTypeError) as exc:
                logger.warning(
                    "Failed to read %s endpoint XYZ %s for pair %s (%s); "
                    "ignoring cached result",
                    label,
                    ep_path,
                    pair_id,
                    exc,
                )
                return None, set()

    roles_with_constraint_metadata: set[str] = set()
    for role, key in _TS_CONSTRAINT_ROLES:
        fix_atoms_key = f"{role}_fix_atoms_indices_json"
        fix_bonds_key = f"{role}_fix_bond_lengths_pairs_json"
        if fix_atoms_key in metadata or fix_bonds_key in metadata:
            roles_with_constraint_metadata.add(role)
        struct = result.get(key)
        if not isinstance(struct, Atoms):
            continue
        fix_atoms = metadata.get(fix_atoms_key)
        fix_bonds = metadata.get(fix_bonds_key)
        if fix_atoms or fix_bonds:
            try:
                reconstruct_constraints_from_index_lists(
                    struct,
                    fix_atoms_indices=fix_atoms,
                    fix_bond_lengths_pairs=fix_bonds,
                )
            except (TypeError, ValueError, IndexError, SCGOValidationError) as exc:
                logger.warning(
                    "Corrupt %s constraint metadata in %s for pair %s (%s); "
                    "ignoring cached result",
                    role,
                    metadata_path,
                    pair_id,
                    exc,
                )
                return None, set()

    for key in _PROVENANCE_KEYS:
        if key in metadata:
            result[key] = metadata[key]
    return result, roles_with_constraint_metadata


def load_completed_neb_result(
    output_dir: str | os.PathLike[str],
    pair_id: str,
) -> dict[str, Any] | None:
    """Return a prior NEB result if ``neb_{pair_id}_metadata.json`` is resume-ready.

    Resume requires ``status == "success"``, ``neb_converged`` true (missing
    treated as not converged), and a readable ``ts_{pair_id}.xyz``. Corrupt or
    incomplete artifacts return ``None`` so the pair is re-run.
    """
    result, _has_constraints = _load_completed_neb_result_with_meta(output_dir, pair_id)
    return result


def serialize_neb_result_fields(result: dict[str, Any]) -> dict[str, Any]:
    """Serialize shared NEB energy, barrier, fidelity, saddle, mechanism, and constraint fields."""
    raw_spring_k = result.get("spring_constant")
    spring_k_json = (
        raw_spring_k
        if isinstance(raw_spring_k, str)
        else _finite_float_or_none(raw_spring_k)
    )
    payload: dict[str, Any] = {
        "pair_id": result["pair_id"],
        "status": result["status"],
        "neb_converged": result.get("neb_converged", False),
        "n_images": result.get("n_images"),
        "spring_constant": spring_k_json,
        "reactant_energy": _finite_float_or_none(result.get("reactant_energy")),
        "product_energy": _finite_float_or_none(result.get("product_energy")),
        "ts_energy": _finite_float_or_none(result.get("ts_energy")),
        "barrier_height": _finite_float_or_none(result.get("barrier_height")),
        "barrier_forward": _finite_float_or_none(result.get("barrier_forward")),
        "barrier_reverse": _finite_float_or_none(result.get("barrier_reverse")),
        "fidelity_single_step": result.get("fidelity_single_step"),
        "fidelity_energy_at_bond_change": result.get("fidelity_energy_at_bond_change"),
        "n_imaginary_modes": result.get("n_imaginary_modes"),
        "saddle_verified": result.get("saddle_verified"),
        "ts_imaginary_freq_cm": _finite_float_or_none(
            result.get("ts_imaginary_freq_cm")
        ),
        "ts_mode_tangent_overlap": _finite_float_or_none(
            result.get("ts_mode_tangent_overlap")
        ),
        "ts_mechanism": result.get("ts_mechanism"),
        **{
            key: _finite_float_or_none(result.get(key))
            for key in TS_MECHANISM_FLOAT_KEYS
        },
        "error": result.get("error"),
    }
    if result["status"] == "success":
        payload["ts_image_index"] = result.get("ts_image_index")
    payload.update(serialize_ts_constraints_metadata(result))
    return payload


def save_neb_result(
    result: dict[str, Any],
    output_dir: str,
    pair_id: str,
    *,
    verbosity: int = 1,
) -> None:
    """Save NEB result: TS and endpoint XYZ (when present) plus metadata JSON.

    Writes:

    - ``ts_{pair_id}.xyz`` on success when a TS geometry is present
    - ``reactant_{pair_id}.xyz`` / ``product_{pair_id}.xyz`` when
      ``reactant_structure`` / ``product_structure`` are on the result dict
    - ``neb_{pair_id}_metadata.json`` (includes schema/version/time and NEB params)

    Metadata uses temp + ``os.replace``. Per-file paths log at verbosity >= 2.
    """
    pair_id = _validate_safe_id(pair_id, "pair_id")
    os.makedirs(output_dir, exist_ok=True)

    ts_path = os.path.join(output_dir, f"ts_{pair_id}.xyz")
    if result["status"] == "success" and result["transition_state"] is not None:
        atomic_write_xyz(
            ts_path, prepare_atoms_for_xyz_export(result["transition_state"])
        )
        log_debug_v(
            logger,
            "Saved TS structure to %s",
            ts_path,
            verbosity=verbosity,
        )
    elif os.path.exists(ts_path):
        with contextlib.suppress(OSError):
            os.unlink(ts_path)

    for label, key in (
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
    ):
        atoms = result.get(key)
        if atoms is not None:
            ep_path = os.path.join(output_dir, f"{label}_{pair_id}.xyz")
            atomic_write_xyz(ep_path, prepare_atoms_for_xyz_export(atoms))
            log_debug_v(
                logger,
                "Saved %s endpoint structure to %s",
                label,
                ep_path,
                verbosity=verbosity,
            )

    extra = {key: result[key] for key in _PROVENANCE_KEYS if key in result}
    extra["neb_backend"] = (
        "torchsim" if result.get("use_torchsim") else result.get("neb_backend", "ase")
    )
    metadata = output_json_provenance(extra=extra)
    metadata.update(serialize_neb_result_fields(result))
    metadata.update(
        {
            "final_fmax": _finite_float_or_none(result.get("final_fmax")),
            "steps_taken": result.get("steps_taken"),
            "force_calls": result.get("force_calls"),
            "neb_tangent_method": result.get("neb_tangent_method"),
        }
    )

    metadata_path = os.path.join(output_dir, f"neb_{pair_id}_metadata.json")
    atomic_write_json(metadata_path, metadata, tmp_prefix=".tmp_neb_")

    log_debug_v(
        logger,
        "Saved NEB metadata to %s",
        metadata_path,
        verbosity=verbosity,
    )


def resume_completed_pair(
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    system_type: SystemType,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    require_first_order_saddle: bool = True,
) -> dict[str, Any] | None:
    """Load a completed pair result (or ``None``) and stamp ``system_type`` / traceability."""
    resumed, roles_with_constraint_metadata = _load_completed_neb_result_with_meta(
        pair_dir, pair_id
    )
    if resumed is None:
        return None
    if require_first_order_saddle and not is_verified_first_order_saddle(resumed):
        return None
    if "freeze_core_geometry" in resumed and bool(
        resumed.get("freeze_core_geometry")
    ) != bool(freeze_core_geometry):
        return None
    eff_target = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        param_name="ts_target_mode",
    )
    if eff_target != "any":
        if system_type in CLUSTER_ADSORBATE_SYSTEM_TYPES:
            if resumed.get("ts_mechanism") != eff_target:
                return None
        elif (
            resumed.get("ts_mechanism") is not None
            and resumed.get("ts_mechanism") != eff_target
        ):
            return None
    if minima and 0 <= i < len(minima) and 0 <= j < len(minima):
        saved_prov = resumed.get("minima_provenance")
        if isinstance(saved_prov, list) and len(saved_prov) == 2:
            cur_provs = (
                minima_provenance_dict(minima, i),
                minima_provenance_dict(minima, j),
            )
            for saved_p, cur_p in zip(saved_prov, cur_provs, strict=True):
                if not isinstance(saved_p, dict):
                    continue
                for id_key in ("unique_id", "final_id", "confid"):
                    sv = saved_p.get(id_key)
                    cv = cur_p.get(id_key)
                    if sv is not None and cv is not None and str(sv) != str(cv):
                        return None
                se = _finite_float_or_none(saved_p.get("energy"))
                ce = _finite_float_or_none(cur_p.get("energy"))
                if se is not None and ce is not None and abs(se - ce) > 1e-3:
                    return None
        # Saved reactant, aligned product, and TS structures all share the aligned
        # reactant (min_i) atom-index frame; never apply unpermuted min_j indices.
        min_i = minima[i][1]
        if min_i is not None:
            for role, key in _TS_CONSTRAINT_ROLES:
                if role not in roles_with_constraint_metadata:
                    _restore_compatible_constraints_from_minimum(
                        resumed.get(key), min_i
                    )
    resumed["system_type"] = system_type
    if "minima_indices" not in resumed:
        attach_minima_traceability(resumed, minima, i, j)
    return resumed


def record_pair_result(
    result: dict[str, Any],
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    system_type: SystemType,
    verbosity: int = 1,
    save: bool = True,
    save_fn: Callable[..., None] | None = None,
) -> None:
    """Stamp ``system_type`` + minima traceability; ``save_fn`` lets runners keep test patches."""
    result["system_type"] = system_type
    attach_minima_traceability(result, minima, i, j)
    if save:
        (save_fn or save_neb_result)(
            result, str(pair_dir), pair_id, verbosity=verbosity
        )


def record_skipped_pair(
    neb_cfg: NebRunConfig,
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    reactant_energy: float,
    product_energy: float,
    error: str,
    use_torchsim: bool,
    use_parallel_neb: bool = False,
    verbosity: int = 1,
    save_fn: Callable[..., None] | None = None,
    status: str = "skipped",
) -> dict[str, Any]:
    """Build, stamp, persist (``save=True``), and return a skipped or failed pair result."""
    res = make_ts_result_from_config(
        neb_cfg,
        pair_id=pair_id,
        use_torchsim=use_torchsim,
        use_parallel_neb=use_parallel_neb,
        reactant_energy=float(reactant_energy),
        product_energy=float(product_energy),
        error=error,
    )
    res["status"] = status
    record_pair_result(
        res,
        minima,
        i,
        j,
        pair_dir=pair_dir,
        pair_id=pair_id,
        system_type=neb_cfg.system_type,
        verbosity=verbosity,
        save=True,
        save_fn=save_fn or save_neb_result,
    )
    return res
