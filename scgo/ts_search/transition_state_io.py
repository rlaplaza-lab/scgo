"""I/O helpers for transition-state search outputs."""

from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from scgo import pair_selection_defaults as _psd
from scgo.algorithms.partition_metadata import (
    reconstruct_constraints_from_index_lists,
)
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_FMAX_THRESHOLD,
    is_auto_sentinel,
)
from scgo.database import (
    extract_minima_from_database_file,
)
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.exceptions import SCGODatabaseError, SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.metadata.atoms import get_tag
from scgo.metadata.provenance import output_json_provenance
from scgo.pair_selection_defaults import (
    PAIR_SCORE_SURF_ADS_D_COV_FLOOR,
    pair_selection_param_defaults,
    resolve_max_endpoint_mismatch,
    resolve_pair_selection_gates,
)
from scgo.param_presets import default_energy_gap_threshold
from scgo.surface.validation import (
    validate_stored_mobile_partition_metadata,
    validate_stored_slab_adsorbate_metadata,
)
from scgo.system_types import SystemType
from scgo.system_types.policy import effective_cluster_adsorbate_target_mode
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.comparators import (
    ComparatorBlocks,
    resolve_pair_cor_max,
)
from scgo.utils.helpers import (
    finite_float_or_none as _finite_float_or_none,
)
from scgo.utils.helpers import (
    get_cluster_formula,
    prepare_atoms_for_xyz_export,
    resolve_energy_tolerance,
    validate_pair_id,
)
from scgo.utils.logging import get_logger
from scgo.utils.phase_logging import format_count_of

from .neb_alignment import (
    _build_distance_comparator,
    _pair_overlay_metrics,
    calculate_structure_similarity,
)
from .neb_checkpoint import (
    _UNSET,
    _Unset,
    _validate_safe_id,
    is_verified_first_order_saddle,
    minima_provenance_dict,
    serialize_neb_result_fields,
)
from .neb_finalize import compute_ts_statistics
from .neb_interpolation import support_reference_symbols

logger = get_logger(__name__)


def _prune_stale_final_ts_xyz(
    final_dir: str | Path,
    formula: str,
    *,
    keep: set[Path] | None = None,
) -> None:
    """Remove superseded ``{formula}_ts_*.xyz`` files in ``final_dir`` not in ``keep``."""
    if not formula:
        return
    keep_paths = {p.resolve() for p in (keep or set())}
    for stale in Path(final_dir).glob(f"{formula}_ts_*.xyz"):
        if stale.resolve() not in keep_paths:
            stale.unlink(missing_ok=True)


_ADSORBATE_PAIR_OVERSAMPLE_CAP = 50


def ts_pair_select_cap(max_pairs: int) -> int:
    """Return oversample size: ``min(max_pairs * 10, max(max_pairs, 50))``."""
    mp = int(max_pairs)
    return min(mp * 10, max(mp, _ADSORBATE_PAIR_OVERSAMPLE_CAP))


def resolve_ts_pair_select_cap(
    max_pairs: int | None,
    *,
    max_endpoint_mismatch: float | str | None = None,
) -> int | None:
    """Return the ``select_structure_pairs`` oversample cap before NEB screening.

    ``max_pairs`` is always enforced as the final NEB budget. Any search with a
    ``max_endpoint_mismatch`` gate (all adsorbate and surface presets, plus
    any ``gas_cluster`` run that sets ``max_endpoint_mismatch``) oversamples
    the candidate pool (:func:`ts_pair_select_cap`) so pre-NEB IDPP/geometry
    screening can backfill past clashing, symmetry-collapsed, or barrierless
    pairs; runs with ``max_endpoint_mismatch=None`` pass ``max_pairs`` through.
    """
    if max_pairs is None or int(max_pairs) <= 0:
        return max_pairs
    if max_endpoint_mismatch is not None:
        return ts_pair_select_cap(int(max_pairs))
    return int(max_pairs)


def load_minima_by_composition(
    base_dir: str,
    composition: list[str] | None = None,
    prefer_final_unique: bool = True,
) -> dict[str, list[tuple[float, Atoms]]]:
    """Load minima from all runs, optionally filtered by composition.

    Scans ``base_dir`` for ``run_*/`` subdirectories containing ``*.db`` database
    files. Extracts minima from all databases and groups by chemical formula.

    By default only ``final_unique_minimum`` rows are loaded (canonical GO
    output). Structural deduplication across runs is left to callers (e.g.
    :func:`scgo.utils.helpers.filter_unique_minima` in TS search).

    Args:
        base_dir: Root directory containing ``run_*/`` subdirectories.
        composition: Optional list of atomic symbols to filter results (e.g., ["Pt", "Au"]).
            If provided, only minima matching this composition are returned.
        prefer_final_unique: If True (default), only final-tagged minima; set False
            to load all relaxed non-TS rows.

    Returns:
        Dictionary mapping composition formula strings to lists of (energy, Atoms) tuples,
        each sorted by energy (lowest first). Returns empty dict if no minima found.

    Example:
        >>> minima = load_minima_by_composition("Pt3_searches", ["Pt", "Pt", "Pt"])
        >>> list(minima.keys())
        ['Pt3']
    """
    if not os.path.exists(base_dir):
        logger.warning("Output directory does not exist: %s", base_dir)
        return {}

    minima_by_formula: dict[str, list[tuple[float, Atoms]]] = {}

    target_formula = get_cluster_formula(composition) if composition else None

    db_files_with_run = list_discovered_db_paths_with_run(
        base_dir, composition=composition
    )

    for db_file, run_id in db_files_with_run:
        if not run_id:
            logger.warning(
                "Skipping database %s: could not resolve run_id from path layout",
                db_file,
            )
            continue
        try:
            try:
                db_relpath = os.path.relpath(db_file, base_dir)
            except (OSError, ValueError):
                db_relpath = os.path.basename(db_file)
            # prefer_final_unique -> require_final so only final_unique_minimum rows load.
            minima = extract_minima_from_database_file(
                db_file,
                run_id=run_id,
                require_final=prefer_final_unique,
                source_db_relpath=db_relpath,
            )

            if not minima:
                continue

            # Get composition from first structure
            first_atoms = minima[0][1]
            symbols = first_atoms.get_chemical_symbols()
            formula = get_cluster_formula(symbols)

            # Filter by target composition if specified
            if target_formula and formula != target_formula:
                continue

            # Add to results with run_id in provenance
            if formula not in minima_by_formula:
                minima_by_formula[formula] = []

            for energy, atoms in minima:
                # Rebuild slab FixAtoms / adsorbate FixBondLengths from the
                # persisted index lists (the TorchSim GA path otherwise writes an
                # unconstrained relaxed row). Additive: a constraint already
                # present on the loaded Atoms (e.g. the native DB round-trip) is
                # never overwritten.
                reconstruct_constraints_from_index_lists(
                    atoms,
                    fix_atoms_indices=get_tag(atoms, "fix_atoms_indices_json"),
                    fix_bond_lengths_pairs=get_tag(
                        atoms, "fix_bond_lengths_pairs_json"
                    ),
                )
                validate_stored_slab_adsorbate_metadata(atoms)
                validate_stored_mobile_partition_metadata(atoms)
                minima_by_formula[formula].append((energy, atoms))

        except (SCGOValidationError, ValueError, OSError, SCGODatabaseError) as e:
            logger.warning(
                "Failed to load minima from %s: %s: %s",
                db_file,
                type(e).__name__,
                e,
            )

    # Sort each formula's minima by energy
    for formula in minima_by_formula:
        minima_by_formula[formula] = sorted(
            minima_by_formula[formula], key=lambda x: x[0]
        )

    return minima_by_formula


def select_structure_pairs(
    minima: list[tuple[float, Atoms]],
    max_pairs: int | None = None,
    energy_gap_threshold: float | str | None = None,
    similarity_tolerance: float = DEFAULT_COMPARATOR_TOL,
    similarity_pair_cor_max: float | str | None = "auto",
    surface_aware: bool = False,
    *,
    use_mic: bool,
    n_slab: int | None = None,
    max_endpoint_mismatch: float | str | None = None,
    adsorbate_aware: bool = False,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None | _Unset = _UNSET,
    pair_core_rms_max: float | str | None | _Unset = _UNSET,
    pair_ads_hop_min: float | str | None | _Unset = _UNSET,
    pair_ads_hop_max: float | str | None | _Unset = _UNSET,
    pair_score_gap_center: float | str | None = None,
    pair_score_gap_width: float | str | None = None,
    pair_score_cum_scale: float | str | None = None,
    pair_score_mismatch_scale: float | str | None = None,
    pair_score_core_rms_scale: float | str | None = None,
    pair_score_w_gap: float | None = None,
    pair_score_w_distinct: float | None = None,
    pair_score_w_mismatch: float | None = None,
    pair_score_w_core: float | None = None,
    max_lattice_shift: int = 1,
    system_type: SystemType | None = None,
) -> list[tuple[int, int]]:
    """Select pairs of minima likely connected by a transition state.

    Endpoints should be close in energy and structurally related, with unequal
    component weights (layout ``[slab | core | adsorbate]``):

    - Bare cluster / bare surface (``adsorbate_aware=False``): fingerprint
      mobile atoms; skip near-duplicates; optionally gate large ``max_diff``.
    - Metal core + adsorbate (gas or on a slab, ``n_core_mobile > 0``):
      hard-gate on core similarity (``max_endpoint_mismatch``,
      ``pair_core_rms_max``). Same-core adsorbate site hops are kept even when
      the adsorbate moves a lot. Ranking uses ``pair_score_*`` knobs.
    - Adsorbate-only (``n_core_mobile == 0``): fingerprint / displace the
      mobile adsorbate; do not skip ``are_similar`` (OH fingerprints are often
      vacuous). ``max_endpoint_mismatch`` gates adsorbate Cartesian travel.

    Scoring / gate defaults come from
    :func:`scgo.pair_selection_defaults.pair_selection_param_defaults` and are
    overridable via ``ts_params`` (see docs).

    When ``max_pairs`` is set, survivors are ranked before taking the top N.
    Callers may pass an adsorbate oversample cap here; the TS runner still
    truncates to the user ``max_pairs`` NEB budget afterward (see
    :func:`resolve_ts_pair_select_cap`).

    Args:
        minima: List of (energy, Atoms) tuples, sorted by energy.
        max_pairs: Maximum number of pairs to generate. If None, all survivors.
        energy_gap_threshold: Max endpoint energy gap (eV).
        similarity_tolerance: Bare-path cumulative duplicate tolerance.
        similarity_pair_cor_max: Bare-path / core fingerprint pair-cor max.
        surface_aware: Select surface vs gas default score scales when overrides
            are omitted.
        use_mic: MIC for fingerprints and adsorbate displacement.
        n_slab: Frozen slab prefix; ignored in comparisons.
        max_endpoint_mismatch: Å gate — core fingerprint when a core exists,
            else adsorbate Cartesian max displacement.
        adsorbate_aware: Use adsorbate multi-component pairing rules.
        n_core_mobile: Metal-core atom count; ``0`` / ``None`` = no core block.
        pair_core_rms_max: Hard max core RMS (Å) for adsorbate+core pairs.
        pair_score_gap_center: Preferred energy gap (eV) for ranking.
        pair_score_gap_width: Gaussian width for the energy-gap score (eV).
        pair_score_cum_scale: Scale (Å) for distinctness / adsorbate-hop term.
        pair_score_mismatch_scale: Scale (Å) for fingerprint ``max_diff`` term.
        pair_score_core_rms_scale: Scale (Å) for core-RMS soft score.
        pair_score_w_gap: Ranking weight for the energy-gap term.
        pair_score_w_distinct: Ranking weight for distinctness / adsorbate hop.
        pair_score_w_mismatch: Ranking weight for fingerprint mismatch.
        pair_score_w_core: Ranking weight for core RMS (adsorbate+core only).
        max_lattice_shift: In-plane images for the slab-core overlay. Match
            the NEB window.

    Returns:
        List of ``(index1, index2)`` with ``index1 < index2``.
    """
    mic = bool(use_mic)

    if len(minima) < 2:
        logger.info("Only %d minima, need at least 2 to pair", len(minima))
        return []

    eff_target_mode = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        param_name="ts_target_mode",
    )

    defaults = pair_selection_param_defaults(
        adsorbate_aware=bool(adsorbate_aware),
        target_mode=eff_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
    )

    slab_len = int(n_slab) if n_slab is not None else 0
    n_core = int(n_core_mobile) if n_core_mobile is not None else 0
    sample_syms = minima[0][1].get_chemical_symbols()
    mob_syms = sample_syms[slab_len:] if len(sample_syms) > slab_len else sample_syms
    core_syms = support_reference_symbols(
        sample_syms,
        n_slab=slab_len,
        n_core=n_core,
        use_slab_when_no_core=bool(adsorbate_aware and surface_aware),
    )
    ads_syms = (
        sample_syms[slab_len + n_core :]
        if adsorbate_aware and len(sample_syms) > slab_len + n_core
        else mob_syms
    )
    d_cov_mob = mean_covalent_bond_length(mob_syms)
    d_cov_core = mean_covalent_bond_length(core_syms) if core_syms else d_cov_mob

    def _raw_or_default(name: str, val: Any) -> Any:
        return defaults.get(name) if val is None else val

    def _gate_or_default(name: str, val: Any) -> Any:
        return defaults.get(name) if isinstance(val, _Unset) else val

    def _resolve_float_weight(name: str, value: float | None) -> float:
        return float(defaults[name] if value is None else value)

    core_rms_min_limit, core_rms_limit, ads_hop_min_limit, ads_hop_max_limit = (
        resolve_pair_selection_gates(
            surface_aware=bool(surface_aware),
            adsorbate_aware=bool(adsorbate_aware),
            target_mode=eff_target_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
            core_symbols=core_syms,
            adsorbate_symbols=ads_syms,
            pair_core_rms_min=_gate_or_default("pair_core_rms_min", pair_core_rms_min),
            pair_core_rms_max=_gate_or_default("pair_core_rms_max", pair_core_rms_max),
            pair_ads_hop_min=_gate_or_default("pair_ads_hop_min", pair_ads_hop_min),
            pair_ads_hop_max=_gate_or_default("pair_ads_hop_max", pair_ads_hop_max),
        )
    )
    inferred_sys_type = (
        ("surface_cluster_adsorbate" if n_core > 0 else "surface_adsorbate")
        if (surface_aware and adsorbate_aware)
        else (
            "gas_cluster_adsorbate"
            if adsorbate_aware
            else ("surface_cluster" if surface_aware else "gas_cluster")
        )
    )
    eff_sys_type = system_type if system_type is not None else inferred_sys_type
    resolved_energy_gap_threshold: float | None
    if is_auto_sentinel(energy_gap_threshold):
        resolved_energy_gap_threshold = default_energy_gap_threshold(
            bool(adsorbate_aware),
            system_type=eff_sys_type,  # type: ignore[arg-type]
        )
    elif energy_gap_threshold is None:
        resolved_energy_gap_threshold = None
    else:
        resolved_energy_gap_threshold = float(energy_gap_threshold)
    mismatch_limit = resolve_max_endpoint_mismatch(
        max_endpoint_mismatch,
        system_type=eff_sys_type,  # type: ignore[arg-type]
        symbols=core_syms if (adsorbate_aware and n_core > 0) else mob_syms,
        target_mode=eff_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
    )

    raw_gap_center = _raw_or_default("pair_score_gap_center", pair_score_gap_center)
    raw_gap_width = _raw_or_default("pair_score_gap_width", pair_score_gap_width)
    raw_cum_scale = _raw_or_default("pair_score_cum_scale", pair_score_cum_scale)
    raw_mismatch_scale = _raw_or_default(
        "pair_score_mismatch_scale", pair_score_mismatch_scale
    )
    raw_core_rms_scale = _raw_or_default(
        "pair_score_core_rms_scale", pair_score_core_rms_scale
    )
    w_gap = _resolve_float_weight("pair_score_w_gap", pair_score_w_gap)
    w_distinct = _resolve_float_weight("pair_score_w_distinct", pair_score_w_distinct)
    w_mismatch = _resolve_float_weight("pair_score_w_mismatch", pair_score_w_mismatch)
    w_core = _resolve_float_weight("pair_score_w_core", pair_score_w_core)

    surviving_records: list[
        tuple[int, int, float, float, float, float, float, float | None, float | None]
    ] = []
    n_skipped_similar = 0
    n_skipped_mismatch = 0
    n_skipped_energy = 0
    n_skipped_core_rms = 0
    n_skipped_core_rms_min = 0
    n_skipped_ads_hop = 0
    fingerprint_core = bool(adsorbate_aware) and n_core > 0
    fp_syms = core_syms if fingerprint_core else mob_syms
    resolved_sim_pair_cor = resolve_pair_cor_max(
        similarity_pair_cor_max,
        symbols=fp_syms,
        ts_mode=True,
    )
    n_atoms0 = len(minima[0][1])
    all_same_len = all(len(m[1]) == n_atoms0 for m in minima)
    if fingerprint_core:
        comp_window: tuple[int, int] | None = (slab_len, slab_len + n_core)
    elif (all_same_len and n_slab is not None and 0 <= slab_len < n_atoms0) or (
        adsorbate_aware and slab_len > 0
    ):
        comp_window = (slab_len, n_atoms0)
    else:
        comp_window = None
    shared_comparator = _build_distance_comparator(
        n_atoms=n_atoms0,
        tol=similarity_tolerance,
        pair_cor_max=resolved_sim_pair_cor,
        mic=mic,
        index_window=comp_window,
        n_top=max(0, n_atoms0 - slab_len),
    )

    def _fingerprint_pair(atoms_i: Atoms, atoms_j: Atoms) -> tuple[float, float, bool]:
        if comp_window is not None and (fingerprint_core or len(atoms_i) == n_atoms0):
            return calculate_structure_similarity(
                atoms_i,
                atoms_j,
                tolerance=similarity_tolerance,
                pair_cor_max=resolved_sim_pair_cor,
                use_mic=mic,
                n_slab=None,
                ignore_fixed_atoms=False,
                comparator=shared_comparator,
                index_window=comp_window,
            )
        if adsorbate_aware and slab_len > 0:
            return calculate_structure_similarity(
                atoms_i,
                atoms_j,
                tolerance=similarity_tolerance,
                pair_cor_max=resolved_sim_pair_cor,
                use_mic=mic,
                n_slab=None,
                ignore_fixed_atoms=False,
                comparator=shared_comparator,
                index_window=(slab_len, len(atoms_i)),
            )
        return calculate_structure_similarity(
            atoms_i,
            atoms_j,
            tolerance=similarity_tolerance,
            pair_cor_max=resolved_sim_pair_cor,
            use_mic=mic,
            n_slab=n_slab,
            comparator=shared_comparator,
        )

    energies_f = [float(m[0]) for m in minima]
    finite_pool_e = [e for e in energies_f if math.isfinite(e)]
    pool_e_min = min(finite_pool_e) if finite_pool_e else 0.0
    pool_e_span = (max(finite_pool_e) - pool_e_min) if len(finite_pool_e) >= 2 else 0.0
    all_finite_sorted = all(
        math.isfinite(energies_f[k])
        and math.isfinite(energies_f[k + 1])
        and energies_f[k] <= energies_f[k + 1]
        for k in range(len(energies_f) - 1)
    )

    overlay_fp_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _skip_mismatch(i_idx: int, j_idx: int, metric: float) -> bool:
        nonlocal n_skipped_mismatch
        if mismatch_limit is not None and metric > float(mismatch_limit):
            n_skipped_mismatch += 1
            logger.debug(
                "Skipping pair (%s, %s): endpoint mismatch too large "
                "(metric=%.3f Å > %.3f Å)",
                i_idx,
                j_idx,
                metric,
                mismatch_limit,
            )
            return True
        return False

    for i in range(len(minima)):
        energy_i = energies_f[i]
        atoms_i = minima[i][1]
        if not math.isfinite(energy_i):
            continue
        for j in range(i + 1, len(minima)):
            energy_j = energies_f[j]
            atoms_j = minima[j][1]
            if not math.isfinite(energy_j):
                continue

            gap = abs(energy_j - energy_i)
            if (
                resolved_energy_gap_threshold is not None
                and gap > resolved_energy_gap_threshold
            ):
                if all_finite_sorted:
                    n_skipped_energy += len(minima) - j
                    break
                n_skipped_energy += 1
                continue

            try:
                cum_diff, max_diff, are_similar = _fingerprint_pair(atoms_i, atoms_j)
            except (SCGOValidationError, ValueError, RuntimeError) as e:
                logger.warning(
                    "Failed to calculate similarity for pair (%s, %s): %s: %s",
                    i,
                    j,
                    type(e).__name__,
                    e,
                )
                logger.debug(
                    "Similarity failure traceback for pair (%s, %s)",
                    i,
                    j,
                    exc_info=True,
                )
                continue

            # Bare: skip near-duplicates. Adsorbate: keep similar cores / vacuous
            # OH fingerprints (site hops are the intended pairs).
            if not adsorbate_aware and are_similar:
                n_skipped_similar += 1
                logger.debug(
                    "Skipping pair (%s, %s): structures too similar "
                    "(cum_diff=%.4f, max_diff=%.3f Å)",
                    i,
                    j,
                    cum_diff,
                    max_diff,
                )
                continue

            if (not adsorbate_aware or fingerprint_core) and _skip_mismatch(
                i, j, float(max_diff)
            ):
                continue

            # One shared overlay feeds both adsorbate-hop and core-RMS metrics
            # (pair gating and NEB alignment then agree by construction).
            core_rms: float | None = None
            ads_hop: float | None = None
            if adsorbate_aware:
                core_rms_c, ads_hop = _pair_overlay_metrics(
                    atoms_i,
                    atoms_j,
                    n_slab=slab_len,
                    n_core=n_core,
                    use_mic=mic,
                    n_adsorbate=n_adsorbate_mobile,
                    max_lattice_shift=max_lattice_shift,
                    fp_cache=overlay_fp_cache,
                )
                if fingerprint_core:
                    core_rms = core_rms_c
                elif _skip_mismatch(
                    i, j, float(ads_hop if ads_hop is not None else max_diff)
                ):
                    continue

            if (
                core_rms is not None
                and core_rms_min_limit is not None
                and core_rms < float(core_rms_min_limit)
            ):
                n_skipped_core_rms_min += 1
                logger.debug(
                    "Skipping pair (%s, %s): core RMS below restructuring floor "
                    "(core_rms=%.3f Å < %.3f Å)",
                    i,
                    j,
                    core_rms,
                    core_rms_min_limit,
                )
                continue

            if (
                core_rms is not None
                and core_rms_limit is not None
                and core_rms > float(core_rms_limit)
            ):
                n_skipped_core_rms += 1
                logger.debug(
                    "Skipping pair (%s, %s): core RMS too large "
                    "(core_rms=%.3f Å > %.3f Å)",
                    i,
                    j,
                    core_rms,
                    core_rms_limit,
                )
                continue

            if ads_hop is not None and (
                (ads_hop_min_limit is not None and ads_hop < float(ads_hop_min_limit))
                or (
                    ads_hop_max_limit is not None and ads_hop > float(ads_hop_max_limit)
                )
            ):
                n_skipped_ads_hop += 1
                logger.debug(
                    "Skipping pair (%s, %s): adsorbate hop %.3f Å outside [min=%s, max=%s]",
                    i,
                    j,
                    ads_hop,
                    ads_hop_min_limit,
                    ads_hop_max_limit,
                )
                continue

            surviving_records.append(
                (
                    i,
                    j,
                    energy_i,
                    energy_j,
                    gap,
                    float(cum_diff),
                    float(max_diff),
                    core_rms,
                    ads_hop,
                )
            )

    scored_pairs: list[tuple[float, int, int]] = []
    if surviving_records:
        gaps_arr = np.array([rec[4] for rec in surviving_records], dtype=float)
        if is_auto_sentinel(raw_gap_center):
            pct, lo_gc, hi_gc = (
                _psd.PAIR_SCORE_GAP_CENTER_ADS
                if adsorbate_aware
                else _psd.PAIR_SCORE_GAP_CENTER_BARE
            )
            gap_center = float(np.clip(np.percentile(gaps_arr, pct), lo_gc, hi_gc))
        else:
            gap_center = float(raw_gap_center)
        if is_auto_sentinel(raw_gap_width):
            iqr_g = float(np.percentile(gaps_arr, 75) - np.percentile(gaps_arr, 25))
            gap_width = float(
                max(
                    _psd.PAIR_SCORE_GAP_WIDTH_MIN,
                    iqr_g,
                    _psd.PAIR_SCORE_GAP_WIDTH_STD_MULT * float(np.std(gaps_arr))
                    + _psd.PAIR_SCORE_GAP_WIDTH_STD_OFFSET,
                )
            )
        else:
            gap_width = float(raw_gap_width)
        cum_scale = (
            float(
                (
                    _psd.PAIR_SCORE_CUM_SCALE_SURF_MULT
                    if surface_aware
                    else _psd.PAIR_SCORE_CUM_SCALE_GAS_MULT
                )
                * max(_psd.PAIR_SCORE_CUM_SCALE_D_COV_FLOOR, d_cov_mob)
            )
            if is_auto_sentinel(raw_cum_scale)
            else float(raw_cum_scale)
        )
        default_core_dist_scale = float(
            (
                _psd.PAIR_SCORE_CORE_DIST_SURF_MULT
                if surface_aware
                else _psd.PAIR_SCORE_CORE_DIST_GAS_MULT
            )
            * max(_psd.PAIR_SCORE_CORE_DIST_D_COV_FLOOR, d_cov_core)
        )
        mismatch_scale = (
            default_core_dist_scale
            if is_auto_sentinel(raw_mismatch_scale)
            else float(raw_mismatch_scale)
        )
        core_rms_scale = (
            default_core_dist_scale
            if is_auto_sentinel(raw_core_rms_scale)
            else float(raw_core_rms_scale)
        )

        def _gauss(val: float, center: float, width: float) -> float:
            return math.exp(-(((val - center) / max(1e-8, width)) ** 2))

        for (
            i,
            j,
            energy_i,
            energy_j,
            gap,
            cum_diff,
            max_diff,
            core_rms,
            ads_hop,
        ) in surviving_records:
            gap_score = _gauss(gap, gap_center, gap_width)
            if adsorbate_aware and eff_target_mode == "nanoparticle_restructuring":
                distinct_score = 1.0 - math.exp(
                    -max(0.0, cum_diff) / max(1e-8, cum_scale)
                )
                mm_w = max(
                    _psd.PAIR_SCORE_RESTRUCT_MM_WIDTH_MIN,
                    _psd.PAIR_SCORE_RESTRUCT_MM_WIDTH_MULT * d_cov_core,
                )
                mismatch_score = _gauss(max(0.0, max_diff), mismatch_scale, mm_w)
                base_score = (
                    w_gap * gap_score
                    + w_distinct * distinct_score
                    + w_mismatch * mismatch_score
                )
                if core_rms is not None and w_core > 0.0:
                    core_bell = _gauss(
                        max(0.0, core_rms),
                        _psd.PAIR_SCORE_RESTRUCT_CORE_BELL_MULT * d_cov_core,
                        core_rms_scale,
                    )
                    damp_num = max(
                        0.0,
                        float(ads_hop or 0.0)
                        - _psd.PAIR_SCORE_RESTRUCT_ADS_DAMP_OFFSET_MULT * d_cov_mob,
                    )
                    damp_den = max(
                        _psd.PAIR_SCORE_RESTRUCT_ADS_DAMP_MIN,
                        _psd.PAIR_SCORE_RESTRUCT_ADS_DAMP_MULT * d_cov_mob,
                    )
                    base_score += w_core * core_bell * math.exp(-damp_num / damp_den)
            elif adsorbate_aware:
                hop_pos = max(0.0, float(ads_hop or 0.0))
                if eff_target_mode == "adsorbate_repositioning":
                    distinct_score = _gauss(
                        hop_pos,
                        _psd.PAIR_SCORE_REPOS_HOP_CENTER_MULT * d_cov_core,
                        max(
                            _psd.PAIR_SCORE_REPOS_HOP_WIDTH_MIN,
                            _psd.PAIR_SCORE_REPOS_HOP_WIDTH_MULT * d_cov_core,
                        ),
                    )
                elif eff_sys_type == "surface_adsorbate":
                    d_surf_ref = max(PAIR_SCORE_SURF_ADS_D_COV_FLOOR, d_cov_core)
                    distinct_score = _gauss(
                        hop_pos,
                        _psd.PAIR_SCORE_SURF_ADS_HOP_CENTER_MULT * d_surf_ref,
                        max(
                            _psd.PAIR_SCORE_SURF_ADS_HOP_WIDTH_MIN,
                            _psd.PAIR_SCORE_SURF_ADS_HOP_WIDTH_MULT * d_surf_ref,
                        ),
                    )
                else:
                    rise = 1.0 - math.exp(-hop_pos / max(1e-8, cum_scale))
                    over = max(
                        0.0,
                        hop_pos - _psd.PAIR_SCORE_ANY_HOP_OVER_MULT * d_cov_core,
                    )
                    over_w = max(
                        _psd.PAIR_SCORE_ANY_HOP_WIDTH_MIN,
                        _psd.PAIR_SCORE_ANY_HOP_WIDTH_MULT * d_cov_core,
                    )
                    distinct_score = rise * _gauss(over, 0.0, over_w)
                mismatch_score = math.exp(
                    -max(0.0, max_diff) / max(1e-8, mismatch_scale)
                )
                base_score = (
                    w_gap * gap_score
                    + w_distinct * distinct_score
                    + w_mismatch * mismatch_score
                )
                if core_rms is not None and w_core > 0.0:
                    base_score += w_core * math.exp(
                        -max(0.0, core_rms) / max(1e-8, core_rms_scale)
                    )
            else:
                distinct_score = 1.0 - math.exp(
                    -max(0.0, cum_diff) / max(1e-8, cum_scale)
                )
                mismatch_score = math.exp(
                    -max(0.0, max_diff) / max(1e-8, mismatch_scale)
                )
                base_score = (
                    w_gap * gap_score
                    + w_distinct * distinct_score
                    + w_mismatch * mismatch_score
                )
            if pool_e_span > 1e-6:
                rel_low = max(0.0, min(energy_i, energy_j) - pool_e_min)
                base_score += _psd.PAIR_SCORE_LOW_ENERGY_BONUS * math.exp(
                    -_psd.PAIR_SCORE_LOW_ENERGY_DECAY * rel_low / pool_e_span
                )
            scored_pairs.append((base_score, i, j))

    if n_skipped_similar:
        logger.debug(
            "Pair selection: skipped %d too-similar candidate pairs",
            n_skipped_similar,
        )
    if n_skipped_mismatch:
        logger.debug(
            "Pair selection: skipped %d high-mismatch candidate pairs",
            n_skipped_mismatch,
        )
    if n_skipped_core_rms:
        logger.debug(
            "Pair selection: skipped %d high core-RMS candidate pairs",
            n_skipped_core_rms,
        )
    if n_skipped_core_rms_min:
        logger.debug(
            "Pair selection: skipped %d low core-RMS candidate pairs",
            n_skipped_core_rms_min,
        )
    if n_skipped_ads_hop:
        logger.debug(
            "Pair selection: skipped %d out-of-range adsorbate-hop candidate pairs",
            n_skipped_ads_hop,
        )

    if not scored_pairs:
        if adsorbate_aware:
            finite_e = [e for e in energies_f if math.isfinite(e)]
            e_span = (max(finite_e) - min(finite_e)) if len(finite_e) >= 2 else 0.0
            logger.warning(
                "Pair selection: no suitable pairs "
                "(energy=%d, mismatch=%d, core_rms=%d, core_rms_min=%d, ads_hop=%d); "
                "energy span=%.3f eV",
                n_skipped_energy,
                n_skipped_mismatch,
                n_skipped_core_rms,
                n_skipped_core_rms_min,
                n_skipped_ads_hop,
                e_span,
            )
        return []

    scored_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    ranked_pairs = [(i, j) for _score, i, j in scored_pairs]
    if max_pairs is None:
        return ranked_pairs
    return ranked_pairs[:max_pairs]


def save_transition_state_results(
    ts_results: list[dict[str, Any]],
    output_dir: str,
    composition: list[str],
    run_context: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    """Save all transition state results to ``results_summary.json``.

    Args:
        ts_results: List of result dictionaries from find_transition_state().
        output_dir: TS results root directory where summary will be saved.
        composition: List of atomic symbols for the composition.
        run_context: Optional NEB/search context merged into the summary.
        run_id: Optional run ID for the current TS search invocation.

    Returns:
        Path to saved summary file.
    """
    os.makedirs(output_dir, exist_ok=True)

    formula = get_cluster_formula(composition)

    summary = output_json_provenance(extra=run_context or {})
    summary.update(
        {
            "composition": composition,
            "formula": formula,
            "num_total_pairs": len(ts_results),
            "num_successful": sum(1 for r in ts_results if r["status"] == "success"),
            "num_converged": sum(1 for r in ts_results if r.get("neb_converged")),
            "current_run_id": run_id,
            "run_metadata_relpath": (
                f"{run_id}/metadata.json" if run_id is not None else None
            ),
            "run_timing_relpath": (
                f"{run_id}/timing.json"
                if run_id is not None
                and os.path.isfile(os.path.join(output_dir, run_id, "timing.json"))
                else None
            ),
            "results": [],
        }
    )

    for result in ts_results:
        # Create JSON-serializable result (remove Atoms objects)
        result_json = serialize_neb_result_fields(result)
        if result.get("minima_indices") is not None:
            result_json["minima_indices"] = result["minima_indices"]
        if result.get("minima_provenance") is not None:
            result_json["minima_provenance"] = result["minima_provenance"]

        summary["results"].append(result_json)

    # Keep statistics aligned with ts_network metadata output.
    summary["statistics"] = compute_ts_statistics(ts_results)

    summary_path = os.path.join(output_dir, "results_summary.json")
    atomic_write_json(summary_path, summary)

    logger.info(
        "TS summary %s: %s, %s",
        summary_path,
        format_count_of(
            summary["num_successful"],
            summary["num_total_pairs"],
            before="succeeded",
        ),
        format_count_of(
            summary["num_converged"],
            summary["num_total_pairs"],
            before="converged",
        ),
    )

    return summary_path


def _cluster_ts_candidates_globally(
    candidates: list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]],
    energy_tolerance: float,
    similarity_tolerance: float,
    similarity_pair_cor_max: float | str | None,
    *,
    use_mic: bool = False,
    n_slab: int | None = None,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = 1.0,
) -> list[list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]]]:
    """Cluster TS candidates by energy + geometry in one deterministic pass."""
    if not candidates:
        return []

    sorted_candidates = sorted(candidates, key=lambda c: (c[0], c[2]))
    clusters: list[list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]]] = []
    representatives: list[tuple[float, Atoms]] = []

    sample_atoms0 = sorted_candidates[0][1]
    n_atoms0 = len(sample_atoms0)
    if isinstance(similarity_pair_cor_max, (int, float)) and not isinstance(
        similarity_pair_cor_max, bool
    ):
        resolved_pair_cor_max = float(similarity_pair_cor_max)
    else:
        all_syms0 = sample_atoms0.get_chemical_symbols()
        slab_prefix0 = max(0, int(n_slab)) if n_slab is not None else 0
        active_syms0 = (
            all_syms0[slab_prefix0:] if len(all_syms0) > slab_prefix0 else all_syms0
        )
        resolved_pair_cor_max = resolve_pair_cor_max(
            similarity_pair_cor_max,
            symbols=active_syms0,
            ts_mode=True,
        )
    all_same_len = all(len(c[1]) == n_atoms0 for c in sorted_candidates)
    fixed_window = (
        (int(n_slab), n_atoms0)
        if blocks is None
        and all_same_len
        and n_slab is not None
        and 0 <= int(n_slab) < n_atoms0
        else None
    )
    shared_comparator = _build_distance_comparator(
        n_atoms=n_atoms0,
        tol=similarity_tolerance,
        pair_cor_max=resolved_pair_cor_max,
        mic=use_mic,
        index_window=fixed_window,
        blocks=blocks,
        component_weights=component_weights,
        cross_weight=cross_weight,
    )

    for cand in sorted_candidates:
        energy, atoms, *_ = cand
        energy_f = float(energy)
        matched_idx: int | None = None

        # Representatives are appended in ascending energy order; scanning
        # backwards lets us break as soon as energy falls outside the window.
        for idx in range(len(representatives) - 1, -1, -1):
            rep_energy, rep_atoms = representatives[idx]
            if energy_f - rep_energy > energy_tolerance:
                break
            _cum, _maxd, are_similar = calculate_structure_similarity(
                rep_atoms,
                atoms,
                tolerance=similarity_tolerance,
                pair_cor_max=resolved_pair_cor_max,
                use_mic=use_mic,
                n_slab=n_slab,
                comparator=shared_comparator,
                blocks=blocks,
                component_weights=component_weights,
                cross_weight=cross_weight,
                index_window=fixed_window,
            )
            if are_similar:
                matched_idx = idx
                break

        if matched_idx is None:
            clusters.append([cand])
            representatives.append((energy_f, atoms))
        else:
            clusters[matched_idx].append(cand)

    return clusters


def write_final_unique_ts(
    ts_results: list[dict[str, Any]],
    output_dir: str,
    composition: list[str],
    energy_tolerance: float | str = "auto",
    similarity_tolerance: float = DEFAULT_COMPARATOR_TOL,
    similarity_pair_cor_max: float | str | None = "auto",
    minima: list | None = None,
    minima_base_dir: str | None = None,
    run_context: dict[str, Any] | None = None,
    surface_aware: bool = False,
    n_slab: int | None = None,
    path_key: str | None = None,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = 1.0,
    require_first_order_saddle: bool = True,
) -> list[dict[str, Any]]:
    """Deduplicate successful TS geometries globally and write unique `.xyz` files.

    Structures that are the same across different minima pairs (e.g. a
    bifurcation TS) are merged into one file. Each returned dict includes
    ``connected_edges`` listing every ``pair_id`` / ``minima_indices`` that
    produced that geometry.

    Returns a list of dictionaries with keys including:
      - ``connected_edges``, ``connected_minima``
      - ``pair_id``, ``minima_indices`` (first edge)
      - ``ts_energy``, ``barrier_height`` (from lowest-energy cluster member)
      - ``filename``, ``neb_converged``, ``n_imaginary_modes``

    Raises:
        SCGOValidationError: If ``path_key`` or any candidate ``pair_id`` is invalid.
        OSError: If output files cannot be created or written.
    """
    if path_key is not None:
        path_key = _validate_safe_id(path_key, "path_key")
    formula = path_key or get_cluster_formula(composition)
    if formula:
        formula = _validate_safe_id(formula, "path_key")

    # Collect successful TS candidates
    candidates: list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]] = []
    for result in ts_results:
        if result.get("status") != "success":
            continue
        if not result.get("neb_converged", False):
            continue
        if require_first_order_saddle and not is_verified_first_order_saddle(result):
            continue
        ts_atoms = result.get("transition_state")
        ts_energy = _finite_float_or_none(result.get("ts_energy"))
        pair_id = result.get("pair_id")
        if ts_atoms is None or ts_energy is None or pair_id is None:
            continue
        # Parse minima indices from pair_id (strict validation)

        minima_indices = validate_pair_id(pair_id)

        candidates.append((ts_energy, ts_atoms.copy(), pair_id, minima_indices, result))

    final_dir = os.path.join(output_dir, "final_unique_ts")
    summary_path = os.path.join(final_dir, "final_unique_ts_summary.json")
    if not candidates:
        if os.path.isdir(final_dir):
            _prune_stale_final_ts_xyz(final_dir, formula, keep=set())
            if os.path.isfile(summary_path):
                with contextlib.suppress(OSError):
                    os.unlink(summary_path)
        logger.info("No successful TSs to deduplicate for %s", formula)
        return []

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    slab_prefix = max(0, int(n_slab)) if n_slab is not None else 0
    cand_syms = candidates[0][1].get_chemical_symbols()
    mob_ts_syms = cand_syms[slab_prefix:] if len(cand_syms) > slab_prefix else cand_syms
    resolved_ts_e_tol = resolve_energy_tolerance(
        energy_tolerance,
        fmax=float((run_context or {}).get("neb_fmax") or DEFAULT_FMAX_THRESHOLD),
        n_mobile=max(1, len(mob_ts_syms)),
    )
    resolved_ts_pair_cor = resolve_pair_cor_max(
        similarity_pair_cor_max,
        symbols=mob_ts_syms,
        ts_mode=True,
    )
    clusters = _cluster_ts_candidates_globally(
        candidates,
        resolved_ts_e_tol,
        similarity_tolerance,
        resolved_ts_pair_cor,
        use_mic=surface_aware,
        n_slab=n_slab,
        blocks=blocks,
        component_weights=component_weights,
        cross_weight=cross_weight,
    )

    summary_list: list[dict[str, Any]] = []
    written_xyz: set[Path] = set()
    rank = 0
    for cluster in clusters:
        cluster_sorted = sorted(cluster, key=lambda c: (c[0], c[2]))
        seen_pair: set[str] = set()
        connected_edges: list[dict[str, Any]] = []
        for _energy, _atoms, pair_id, minima_indices, result in cluster_sorted:
            if pair_id in seen_pair:
                continue
            seen_pair.add(pair_id)
            raw_edge_imag = result.get("n_imaginary_modes")
            edge: dict[str, Any] = {
                "pair_id": pair_id,
                "minima_indices": [int(minima_indices[0]), int(minima_indices[1])],
                "barrier_height": _finite_float_or_none(result.get("barrier_height")),
                "neb_converged": bool(result.get("neb_converged", False)),
                "n_imaginary_modes": (
                    int(raw_edge_imag) if raw_edge_imag is not None else None
                ),
                "reactant_energy": _finite_float_or_none(result.get("reactant_energy")),
                "product_energy": _finite_float_or_none(result.get("product_energy")),
                "barrier_forward": _finite_float_or_none(result.get("barrier_forward")),
                "barrier_reverse": _finite_float_or_none(result.get("barrier_reverse")),
            }
            if minima is not None:
                i, j = minima_indices
                edge["minima_provenance"] = [
                    minima_provenance_dict(minima, i),
                    minima_provenance_dict(minima, j),
                ]
            connected_edges.append(edge)

        connected_edges.sort(
            key=lambda e: (e["minima_indices"][0], e["minima_indices"][1])
        )

        energy, atoms, rep_pair_id, rep_minima_indices, result = cluster_sorted[0]
        pair_id = str(rep_pair_id)
        rep_indices_list = [int(rep_minima_indices[0]), int(rep_minima_indices[1])]

        connected_minima_sorted = sorted(
            {idx for e in connected_edges for idx in e["minima_indices"]}
        )

        rank += 1
        atoms_clean = atoms.copy()
        if not surface_aware:
            atoms_clean.center()

        if len(connected_edges) > 1:
            filename = f"{formula}_ts_{rank:02d}.xyz"
        else:
            filename = f"{formula}_ts_{rank:02d}_pair_{pair_id}.xyz"
        filepath = os.path.join(final_dir, filename)
        atomic_write_xyz(filepath, prepare_atoms_for_xyz_export(atoms_clean))
        written_xyz.add(Path(filepath))

        raw_item_imag = result.get("n_imaginary_modes")
        item: dict[str, Any] = {
            "pair_id": pair_id,
            "ts_energy": float(energy),
            "barrier_height": _finite_float_or_none(result.get("barrier_height")),
            "minima_indices": rep_indices_list,
            "connected_edges": connected_edges,
            "connected_minima": connected_minima_sorted,
            "filename": filepath,
            "neb_converged": bool(result.get("neb_converged", False)),
            "n_imaginary_modes": (
                int(raw_item_imag) if raw_item_imag is not None else None
            ),
            "_atoms_obj": atoms,
        }
        if result.get("ts_mechanism") is not None:
            item["ts_mechanism"] = result.get("ts_mechanism")
            item["ts_mode_core_weight"] = _finite_float_or_none(
                result.get("ts_mode_core_weight")
            )
            item["ts_mode_adsorbate_weight"] = _finite_float_or_none(
                result.get("ts_mode_adsorbate_weight")
            )
        if minima is not None:
            i, j = rep_indices_list
            item["minima_provenance"] = [
                minima_provenance_dict(minima, i),
                minima_provenance_dict(minima, j),
            ]
        summary_list.append(item)

    # Write summary (serialize without Atoms objects)
    serializable_summary = []
    for item in summary_list:
        serial_item = {k: v for k, v in item.items() if k != "_atoms_obj"}
        serializable_summary.append(serial_item)

    summary_data: dict[str, Any] = output_json_provenance(extra=run_context or {})
    summary_data.update({"formula": formula, "unique_ts": serializable_summary})
    if minima_base_dir is not None:
        summary_data["minima_base_dir"] = minima_base_dir
    atomic_write_json(summary_path, summary_data)
    _prune_stale_final_ts_xyz(final_dir, formula, keep=written_xyz)
    logger.info(
        "Unique TS: %d structures in %s, summary %s",
        len(summary_list),
        final_dir,
        summary_path,
    )

    return summary_list
