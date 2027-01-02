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
from scgo.surface.layers import top_slab_layer_indices
from scgo.surface.validation import (
    validate_stored_mobile_partition_metadata,
    validate_stored_slab_adsorbate_metadata,
)
from scgo.system_types import SystemType
from scgo.system_types.policy import effective_cluster_adsorbate_target_mode
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.comparators import (
    ComparatorBlock,
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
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
from scgo.utils.output_paths import prune_stale_xyz_files
from scgo.utils.phase_logging import format_count_of
from scgo.utils.validation import extract_fixatoms_indices, validate_int_bounds

from .neb_alignment import (
    _active_block_symbols,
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
from .neb_interpolation import mobile_chemical_symbols, support_reference_symbols
from .ts_network import _is_periodic_or_surface_atoms

logger = get_logger(__name__)

_ADSORBATE_PAIR_OVERSAMPLE_CAP = 50


def _validate_optional_max_pairs(max_pairs: int | None) -> int | None:
    if max_pairs is None:
        return None
    return validate_int_bounds("max_pairs", max_pairs, min_val=1)


def resolve_ts_pair_select_cap(
    max_pairs: int | None,
    *,
    max_endpoint_mismatch: float | str | None = None,
) -> int | None:
    """Oversample candidate pairs before NEB screening when ``max_endpoint_mismatch`` is set."""
    validated = _validate_optional_max_pairs(max_pairs)
    if validated is None:
        return None
    if max_endpoint_mismatch is not None:
        return min(validated * 10, max(validated * 2, _ADSORBATE_PAIR_OVERSAMPLE_CAP))
    return validated


def load_minima_by_composition(
    base_dir: str,
    composition: list[str] | None = None,
    prefer_final_unique: bool = True,
) -> dict[str, list[tuple[float, Atoms]]]:
    """Load minima from ``run_*/`` DBs under ``base_dir``, grouped by formula and sorted by energy.

    When ``prefer_final_unique=True`` (default), strictly requires rows tagged
    ``final_unique_minimum=True`` with no silent fallback to untagged rows.
    """
    if not os.path.exists(base_dir):
        logger.warning("Output directory does not exist: %s", base_dir)
        return {}

    minima_by_formula: dict[str, list[tuple[float, Atoms]]] = {}

    target_formula = get_cluster_formula(composition) if composition else None

    for db_file, run_id in list_discovered_db_paths_with_run(
        base_dir, composition=composition
    ):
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
            minima = extract_minima_from_database_file(
                db_file,
                run_id=run_id,
                require_final=prefer_final_unique,
                source_db_relpath=db_relpath,
            )
            if not minima:
                continue
            formula = get_cluster_formula(minima[0][1].get_chemical_symbols())
            if target_formula and formula != target_formula:
                continue
            bucket = minima_by_formula.setdefault(formula, [])
            for energy, atoms in minima:
                reconstruct_constraints_from_index_lists(
                    atoms,
                    fix_atoms_indices=get_tag(atoms, "fix_atoms_indices_json"),
                    fix_bond_lengths_pairs=get_tag(
                        atoms, "fix_bond_lengths_pairs_json"
                    ),
                )
                validate_stored_slab_adsorbate_metadata(atoms)
                validate_stored_mobile_partition_metadata(atoms)
                bucket.append((energy, atoms))
        except (SCGOValidationError, ValueError, OSError, SCGODatabaseError) as e:
            logger.warning(
                "Failed to load minima from %s: %s: %s", db_file, type(e).__name__, e
            )

    for formula, entries in minima_by_formula.items():
        minima_by_formula[formula] = sorted(
            entries,
            key=lambda x: (0, float(x[0])) if math.isfinite(float(x[0])) else (1, 0.0),
        )
    return minima_by_formula


def _score_surviving_pairs(
    surviving_records: list[
        tuple[int, int, float, float, float, float, float, float | None, float | None]
    ],
    cfg: dict[str, Any],
    *,
    pool_e_min: float,
    pool_e_span: float,
) -> list[tuple[float, int, int]]:
    """Rank surviving candidate pairs by energy gap, distinctness, mismatch, and core RMS."""
    if not surviving_records:
        return []
    adsorbate_aware = bool(cfg["adsorbate_aware"])
    surface_aware = bool(cfg["surface_aware"])
    eff_target_mode, eff_sys_type = cfg["eff_target_mode"], cfg["eff_sys_type"]
    d_cov_mob, d_cov_core = float(cfg["d_cov_mob"]), float(cfg["d_cov_core"])
    raw = cfg["raw_scales"]
    w = cfg["weights"]

    gaps_arr = np.array([rec[4] for rec in surviving_records], dtype=float)
    raw_gc, raw_gw = raw["pair_score_gap_center"], raw["pair_score_gap_width"]
    if is_auto_sentinel(raw_gc):
        pct, lo_gc, hi_gc = (
            _psd.PAIR_SCORE_GAP_CENTER_ADS
            if adsorbate_aware
            else _psd.PAIR_SCORE_GAP_CENTER_BARE
        )
        gap_center = float(np.clip(np.percentile(gaps_arr, pct), lo_gc, hi_gc))
    else:
        gap_center = float(raw_gc)
    if is_auto_sentinel(raw_gw):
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
        gap_width = float(raw_gw)
    raw_cum = raw["pair_score_cum_scale"]
    cum_scale = (
        float(
            (
                _psd.PAIR_SCORE_CUM_SCALE_SURF_MULT
                if surface_aware
                else _psd.PAIR_SCORE_CUM_SCALE_GAS_MULT
            )
            * max(_psd.PAIR_SCORE_CUM_SCALE_D_COV_FLOOR, d_cov_mob)
        )
        if is_auto_sentinel(raw_cum)
        else float(raw_cum)
    )
    def_core_scale = float(
        (
            _psd.PAIR_SCORE_CORE_DIST_SURF_MULT
            if surface_aware
            else _psd.PAIR_SCORE_CORE_DIST_GAS_MULT
        )
        * max(_psd.PAIR_SCORE_CORE_DIST_D_COV_FLOOR, d_cov_core)
    )
    mismatch_scale = (
        def_core_scale
        if is_auto_sentinel(raw["pair_score_mismatch_scale"])
        else float(raw["pair_score_mismatch_scale"])
    )
    core_rms_scale = (
        def_core_scale
        if is_auto_sentinel(raw["pair_score_core_rms_scale"])
        else float(raw["pair_score_core_rms_scale"])
    )
    w_gap, w_distinct, w_mismatch, w_core = (
        w["pair_score_w_gap"],
        w["pair_score_w_distinct"],
        w["pair_score_w_mismatch"],
        w["pair_score_w_core"],
    )

    def _gauss(val: float, center: float, width: float) -> float:
        return math.exp(-(((val - center) / max(1e-8, width)) ** 2))

    scored_pairs: list[tuple[float, int, int]] = []
    is_restruct = adsorbate_aware and eff_target_mode == "nanoparticle_restructuring"
    for i, j, e_i, e_j, gap, cum_diff, max_diff, core_rms, ads_hop in surviving_records:
        gap_score = _gauss(gap, gap_center, gap_width)
        if is_restruct:
            distinct_score = 1.0 - math.exp(-max(0.0, cum_diff) / max(1e-8, cum_scale))
            mm_w = max(
                _psd.PAIR_SCORE_RESTRUCT_MM_WIDTH_MIN,
                _psd.PAIR_SCORE_RESTRUCT_MM_WIDTH_MULT * d_cov_core,
            )
            mismatch_score = _gauss(max(0.0, max_diff), mismatch_scale, mm_w)
        else:
            mismatch_score = math.exp(-max(0.0, max_diff) / max(1e-8, mismatch_scale))
            if adsorbate_aware:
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
                    over = max(
                        0.0, hop_pos - _psd.PAIR_SCORE_ANY_HOP_OVER_MULT * d_cov_core
                    )
                    over_w = max(
                        _psd.PAIR_SCORE_ANY_HOP_WIDTH_MIN,
                        _psd.PAIR_SCORE_ANY_HOP_WIDTH_MULT * d_cov_core,
                    )
                    distinct_score = (
                        1.0 - math.exp(-hop_pos / max(1e-8, cum_scale))
                    ) * _gauss(over, 0.0, over_w)
            else:
                distinct_score = 1.0 - math.exp(
                    -max(0.0, cum_diff) / max(1e-8, cum_scale)
                )

        base_score = (
            w_gap * gap_score
            + w_distinct * distinct_score
            + w_mismatch * mismatch_score
        )
        if adsorbate_aware and core_rms is not None and w_core > 0.0:
            if is_restruct:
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
            else:
                base_score += w_core * math.exp(
                    -max(0.0, core_rms) / max(1e-8, core_rms_scale)
                )
        if pool_e_span > 1e-6:
            rel_low = max(0.0, min(e_i, e_j) - pool_e_min)
            base_score += _psd.PAIR_SCORE_LOW_ENERGY_BONUS * math.exp(
                -_psd.PAIR_SCORE_LOW_ENERGY_DECAY * rel_low / pool_e_span
            )
        scored_pairs.append((base_score, i, j))
    return scored_pairs


def _resolve_pair_selection_gates_and_weights(
    sample_syms: list[str],
    *,
    surface_aware: bool,
    adsorbate_aware: bool,
    mic: bool,
    n_slab: int | None,
    n_core_mobile: int | None,
    n_adsorbate_mobile: int | None,
    ts_target_mode: str | None,
    freeze_core_geometry: bool,
    energy_gap_threshold: float | str | None,
    max_endpoint_mismatch: float | str | None,
    similarity_tolerance: float,
    similarity_pair_cor_max: float | str | None,
    max_lattice_shift: int,
    system_type: SystemType | None,
    gate_overrides: tuple[Any, Any, Any, Any],
    score_scales: tuple[Any, Any, Any, Any, Any],
    score_weights: tuple[float | None, float | None, float | None, float | None],
) -> dict[str, Any]:
    """Resolve covalent scales, pair-selection gates, and scoring weights."""
    eff_target_mode = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        param_name="ts_target_mode",
    )
    defaults = pair_selection_param_defaults(
        adsorbate_aware=adsorbate_aware,
        target_mode=eff_target_mode,
        freeze_core_geometry=freeze_core_geometry,
    )
    slab_len = int(n_slab) if n_slab is not None else 0
    n_core = int(n_core_mobile) if n_core_mobile is not None else 0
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

    gate_keys = (
        "pair_core_rms_min",
        "pair_core_rms_max",
        "pair_ads_hop_min",
        "pair_ads_hop_max",
    )
    cmin, cmax, amin, amax = resolve_pair_selection_gates(
        surface_aware=surface_aware,
        adsorbate_aware=adsorbate_aware,
        target_mode=eff_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        core_symbols=core_syms,
        adsorbate_symbols=ads_syms,
        **{
            k: (defaults.get(k) if isinstance(v, _Unset) else v)
            for k, v in zip(gate_keys, gate_overrides, strict=True)
        },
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
    eff_sys_type = system_type or inferred_sys_type
    resolved_gap = (
        default_energy_gap_threshold(adsorbate_aware, system_type=eff_sys_type)  # type: ignore[arg-type]
        if is_auto_sentinel(energy_gap_threshold)
        else (None if energy_gap_threshold is None else float(energy_gap_threshold))
    )
    mismatch_limit = resolve_max_endpoint_mismatch(
        max_endpoint_mismatch,
        system_type=eff_sys_type,  # type: ignore[arg-type]
        symbols=core_syms if (adsorbate_aware and n_core > 0) else mob_syms,
        target_mode=eff_target_mode,
        freeze_core_geometry=freeze_core_geometry,
    )
    scale_keys = (
        "pair_score_gap_center",
        "pair_score_gap_width",
        "pair_score_cum_scale",
        "pair_score_mismatch_scale",
        "pair_score_core_rms_scale",
    )
    weight_keys = (
        "pair_score_w_gap",
        "pair_score_w_distinct",
        "pair_score_w_mismatch",
        "pair_score_w_core",
    )
    return {
        "surface_aware": surface_aware,
        "adsorbate_aware": adsorbate_aware,
        "mic": mic,
        "n_slab": n_slab,
        "n_adsorbate_mobile": n_adsorbate_mobile,
        "similarity_tolerance": similarity_tolerance,
        "similarity_pair_cor_max": similarity_pair_cor_max,
        "max_lattice_shift": max_lattice_shift,
        "eff_target_mode": eff_target_mode,
        "eff_sys_type": eff_sys_type,
        "slab_len": slab_len,
        "n_core": n_core,
        "mob_syms": mob_syms,
        "core_syms": core_syms,
        "d_cov_mob": d_cov_mob,
        "d_cov_core": d_cov_core,
        "gates": (
            float("-inf") if cmin is None else float(cmin),
            float("inf") if cmax is None else float(cmax),
            float("-inf") if amin is None else float(amin),
            float("inf") if amax is None else float(amax),
        ),
        "resolved_gap": resolved_gap,
        "mismatch_limit": (
            float("inf") if mismatch_limit is None else float(mismatch_limit)
        ),
        "raw_scales": {
            k: (defaults.get(k) if v is None else v)
            for k, v in zip(scale_keys, score_scales, strict=True)
        },
        "weights": {
            k: float(defaults[k] if v is None else v)
            for k, v in zip(weight_keys, score_weights, strict=True)
        },
    }


def _evaluate_candidate_pair(
    i: int,
    j: int,
    energies_f: list[float],
    minima: list[tuple[float, Atoms]],
    gap: float,
    cfg: dict[str, Any],
) -> tuple[
    tuple[int, int, float, float, float, float, float, float | None, float | None]
    | None,
    str | None,
]:
    """Evaluate one candidate pair against similarity, mismatch, core-RMS, and hop gates."""
    energy_i, energy_j = energies_f[i], energies_f[j]
    atoms_i, atoms_j = minima[i][1], minima[j][1]
    slab_len, adsorbate_aware, mic = cfg["slab_len"], cfg["adsorbate_aware"], cfg["mic"]
    fingerprint_core, comp_window = cfg["fingerprint_core"], cfg["comp_window"]
    if adsorbate_aware and not fingerprint_core and len(atoms_i) - slab_len <= 1:
        cum_diff, max_diff, are_similar = 0.0, 0.0, True
    else:
        try:
            if (
                cfg["use_direct_comp"]
                and len(atoms_i) == len(atoms_j)
                and (fingerprint_core or len(atoms_i) == cfg["n_atoms0"])
            ):
                comp = cfg["shared_comparator"]
                cum_diff, max_diff = comp.get_differences(atoms_i, atoms_j)
                are_similar = cum_diff < comp.tol and max_diff < comp.pair_cor_max
            else:
                if comp_window is not None and (
                    fingerprint_core or len(atoms_i) == cfg["n_atoms0"]
                ):
                    sim_kw: dict[str, Any] = {
                        "n_slab": None,
                        "ignore_fixed_atoms": False,
                        "index_window": comp_window,
                    }
                elif adsorbate_aware and slab_len > 0:
                    sim_kw = {
                        "n_slab": None,
                        "ignore_fixed_atoms": False,
                        "index_window": (slab_len, len(atoms_i)),
                    }
                else:
                    sim_kw = {"n_slab": cfg["n_slab"] if slab_len > 0 else None}
                cum_diff, max_diff, are_similar = calculate_structure_similarity(
                    atoms_i,
                    atoms_j,
                    tolerance=cfg["similarity_tolerance"],
                    pair_cor_max=cfg["resolved_sim_pair_cor"],
                    use_mic=mic,
                    comparator=cfg["shared_comparator"],
                    **sim_kw,
                )
        except (SCGOValidationError, ValueError, RuntimeError) as e:
            logger.warning(
                "Failed to calculate similarity for pair (%s, %s): %s: %s",
                i,
                j,
                type(e).__name__,
                e,
            )
            logger.debug(
                "Similarity failure traceback for pair (%s, %s)", i, j, exc_info=True
            )
            return None, "similarity_error"

    if not adsorbate_aware and are_similar:
        return None, "similar"

    mm_lim = float(cfg["mismatch_limit"])
    core_rms: float | None = None
    ads_hop: float | None = None
    if adsorbate_aware:
        if fingerprint_core and float(max_diff) > mm_lim:
            logger.debug(
                "Skipping pair (%s, %s): endpoint mismatch too large (metric=%.3f Å > %.3f Å)",
                i,
                j,
                float(max_diff),
                mm_lim,
            )
            return None, "mismatch"
        core_rms_c, ads_hop = _pair_overlay_metrics(
            atoms_i,
            atoms_j,
            n_slab=slab_len,
            n_core=cfg["n_core"],
            use_mic=mic,
            n_adsorbate=cfg["n_adsorbate_mobile"],
            max_lattice_shift=cfg["max_lattice_shift"],
            fp_cache=cfg["overlay_fp_cache"],
        )
        if fingerprint_core:
            core_rms = core_rms_c
        mm_metric = (
            float("-inf")
            if fingerprint_core
            else float(ads_hop if ads_hop is not None else max_diff)
        )
    else:
        mm_metric = float(max_diff)

    if mm_metric > mm_lim:
        logger.debug(
            "Skipping pair (%s, %s): endpoint mismatch too large (metric=%.3f Å > %.3f Å)",
            i,
            j,
            mm_metric,
            mm_lim,
        )
        return None, "mismatch"

    cmin, cmax, amin, amax = cfg["gates"]
    if core_rms is not None:
        if core_rms < cmin:
            return None, "core_rms_min"
        if core_rms > cmax:
            return None, "core_rms"
    if ads_hop is not None and (ads_hop < amin or ads_hop > amax):
        return None, "ads_hop"

    return (
        i,
        j,
        energy_i,
        energy_j,
        gap,
        float(cum_diff),
        float(max_diff),
        core_rms,
        ads_hop,
    ), None


def _filter_and_score_pairs(
    minima: list[tuple[float, Atoms]], cfg: dict[str, Any]
) -> list[tuple[float, int, int]]:
    """Filter candidate minima pairs through geometric/energy gates and score survivors."""
    slab_len, adsorbate_aware = cfg["slab_len"], cfg["adsorbate_aware"]
    fingerprint_core = adsorbate_aware and cfg["n_core"] > 0
    resolved_sim_pair_cor = resolve_pair_cor_max(
        cfg["similarity_pair_cor_max"],
        symbols=cfg["core_syms"] if fingerprint_core else cfg["mob_syms"],
        ts_mode=True,
    )
    n_atoms0 = len(minima[0][1])
    all_same_len = all(len(m[1]) == n_atoms0 for m in minima)
    if fingerprint_core:
        comp_window: tuple[int, int] | None = (slab_len, slab_len + cfg["n_core"])
    elif (all_same_len or adsorbate_aware) and 0 < slab_len < n_atoms0:
        comp_window = (slab_len, n_atoms0)
    else:
        comp_window = None
        if all_same_len and n_atoms0 > 0:
            fixed_sets = [extract_fixatoms_indices(m[1]) for m in minima]
            first_fixed = fixed_sets[0]
            if all(fs == first_fixed for fs in fixed_sets):
                if not first_fixed:
                    slab_tags = [get_tag(m[1], "n_slab_atoms") for m in minima]
                    first_tag = slab_tags[0]
                    if first_tag is None and all(t is None for t in slab_tags):
                        comp_window = (0, n_atoms0)
                    elif (
                        isinstance(first_tag, (int, np.integer))
                        and not isinstance(first_tag, bool)
                        and 0 <= int(first_tag) < n_atoms0
                        and all(t == first_tag for t in slab_tags)
                    ):
                        comp_window = (int(first_tag), n_atoms0)
                elif len(first_fixed) < n_atoms0:
                    mob_idx = [k for k in range(n_atoms0) if k not in first_fixed]
                    if mob_idx[-1] - mob_idx[0] + 1 == len(mob_idx):
                        comp_window = (mob_idx[0], mob_idx[-1] + 1)
    surface_reg_blocks: ComparatorBlocks | None = None
    if (
        cfg["eff_sys_type"] == "surface"
        and not adsorbate_aware
        and all_same_len
        and 0 < slab_len < n_atoms0
    ):
        fixed_top = tuple(
            top_slab_layer_indices(
                np.asarray(minima[0][1].get_positions()[:slab_len], dtype=float), 2
            )
        )
        if fixed_top:
            surface_reg_blocks = ComparatorBlocks(
                blocks=(
                    ComparatorBlock(role="fixed_slab", indices=fixed_top),
                    ComparatorBlock(
                        role="mobile_slab",
                        indices=tuple(range(slab_len, n_atoms0)),
                    ),
                )
            )
    shared_comp = (
        PureInteratomicDistanceComparator(
            tol=cfg["similarity_tolerance"],
            pair_cor_max=resolved_sim_pair_cor,
            mic=cfg["mic"],
            blocks=surface_reg_blocks,
        )
        if surface_reg_blocks is not None
        else _build_distance_comparator(
            n_atoms=n_atoms0,
            tol=cfg["similarity_tolerance"],
            pair_cor_max=resolved_sim_pair_cor,
            mic=cfg["mic"],
            index_window=comp_window,
            n_top=max(0, n_atoms0 - slab_len),
        )
    )
    cfg.update(
        {
            "fingerprint_core": fingerprint_core,
            "n_atoms0": n_atoms0,
            "comp_window": comp_window,
            "use_direct_comp": comp_window is not None
            or surface_reg_blocks is not None,
            "resolved_sim_pair_cor": resolved_sim_pair_cor,
            "shared_comparator": shared_comp,
            "overlay_fp_cache": {},
        }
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
    gap_lim = cfg["resolved_gap"]
    skips = dict.fromkeys(
        (
            "similar",
            "mismatch",
            "energy",
            "core_rms",
            "core_rms_min",
            "ads_hop",
            "similarity_error",
        ),
        0,
    )
    surviving: list[
        tuple[int, int, float, float, float, float, float, float | None, float | None]
    ] = []

    for i in range(len(minima)):
        if not math.isfinite(energies_f[i]):
            continue
        for j in range(i + 1, len(minima)):
            if not math.isfinite(energies_f[j]):
                continue
            gap = abs(energies_f[j] - energies_f[i])
            if gap_lim is not None and gap > gap_lim:
                if all_finite_sorted:
                    skips["energy"] += len(minima) - j
                    break
                skips["energy"] += 1
                continue
            rec, reason = _evaluate_candidate_pair(i, j, energies_f, minima, gap, cfg)
            if rec is not None:
                surviving.append(rec)
            elif reason is not None:
                skips[reason] += 1

    scored_pairs = _score_surviving_pairs(
        surviving, cfg, pool_e_min=pool_e_min, pool_e_span=pool_e_span
    )
    for key, label in (
        ("similar", "too-similar"),
        ("mismatch", "high-mismatch"),
        ("core_rms", "high core-RMS"),
        ("core_rms_min", "low core-RMS"),
        ("ads_hop", "out-of-range adsorbate-hop"),
        ("similarity_error", "similarity-error"),
    ):
        if skips[key]:
            logger.debug(
                "Pair selection: skipped %d %s candidate pairs", skips[key], label
            )
    if not scored_pairs and (adsorbate_aware or skips["similarity_error"]):
        logger.warning(
            "Pair selection: no suitable pairs "
            "(energy=%d, mismatch=%d, core_rms=%d, core_rms_min=%d, ads_hop=%d, "
            "similarity_error=%d); energy span=%.3f eV",
            skips["energy"],
            skips["mismatch"],
            skips["core_rms"],
            skips["core_rms_min"],
            skips["ads_hop"],
            skips["similarity_error"],
            pool_e_span,
        )
    return scored_pairs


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
    """Select and rank pairs of minima likely connected by a transition state.

    Applies energy-gap, structural similarity, endpoint-mismatch, core-RMS, and
    adsorbate-hop gates from :func:`scgo.pair_selection_defaults.pair_selection_param_defaults`
    over layout ``[slab | core | adsorbate]``, returning ``(index1, index2)`` with
    ``index1 < index2``.
    """
    max_pairs = _validate_optional_max_pairs(max_pairs)
    if len(minima) < 2:
        logger.info("Only %d minima, need at least 2 to pair", len(minima))
        return []
    cfg = _resolve_pair_selection_gates_and_weights(
        minima[0][1].get_chemical_symbols(),
        surface_aware=bool(surface_aware),
        adsorbate_aware=bool(adsorbate_aware),
        mic=bool(use_mic),
        n_slab=n_slab,
        n_core_mobile=n_core_mobile,
        n_adsorbate_mobile=n_adsorbate_mobile,
        ts_target_mode=ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        energy_gap_threshold=energy_gap_threshold,
        max_endpoint_mismatch=max_endpoint_mismatch,
        similarity_tolerance=similarity_tolerance,
        similarity_pair_cor_max=similarity_pair_cor_max,
        max_lattice_shift=max_lattice_shift,
        system_type=system_type,
        gate_overrides=(
            pair_core_rms_min,
            pair_core_rms_max,
            pair_ads_hop_min,
            pair_ads_hop_max,
        ),
        score_scales=(
            pair_score_gap_center,
            pair_score_gap_width,
            pair_score_cum_scale,
            pair_score_mismatch_scale,
            pair_score_core_rms_scale,
        ),
        score_weights=(
            pair_score_w_gap,
            pair_score_w_distinct,
            pair_score_w_mismatch,
            pair_score_w_core,
        ),
    )
    scored_pairs = _filter_and_score_pairs(minima, cfg)
    if not scored_pairs:
        return []
    scored_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    ranked = [(i, j) for _score, i, j in scored_pairs]
    return ranked if max_pairs is None else ranked[:max_pairs]


def save_transition_state_results(
    ts_results: list[dict[str, Any]],
    output_dir: str,
    composition: list[str],
    run_context: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> str:
    """Save all transition state results and statistics to ``results_summary.json``."""
    os.makedirs(output_dir, exist_ok=True)

    formula = get_cluster_formula(composition)

    summary = output_json_provenance(extra=run_context or {})
    summary.update(
        {
            "composition": composition,
            "formula": formula,
            "num_total_pairs": len(ts_results),
            "num_successful": sum(
                1 for r in ts_results if r.get("status") == "success"
            ),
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
    if blocks is not None:
        active_syms0 = _active_block_symbols(sample_atoms0, blocks, component_weights)
    else:
        active_syms0 = mobile_chemical_symbols(sample_atoms0, n_slab=n_slab)
    resolved_pair_cor_max = resolve_pair_cor_max(
        similarity_pair_cor_max, symbols=active_syms0, ts_mode=True
    )
    all_same_len = all(len(c[1]) == n_atoms0 for c in sorted_candidates)
    fixed_window = (
        (int(n_slab), n_atoms0)
        if blocks is None
        and all_same_len
        and n_slab is not None
        and 0 < int(n_slab) < n_atoms0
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


def _collect_eligible_ts_candidates(
    ts_results: list[dict[str, Any]],
    *,
    require_first_order_saddle: bool = True,
) -> list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]]:
    """Filter successful, converged, saddle-verified TS results into candidate tuples."""
    candidates: list[tuple[float, Atoms, str, tuple[int, int], dict[str, Any]]] = []
    for result in ts_results:
        if result.get("status") != "success" or not result.get("neb_converged", False):
            continue
        if require_first_order_saddle and not is_verified_first_order_saddle(result):
            continue
        ts_atoms = result.get("transition_state")
        ts_energy = _finite_float_or_none(result.get("ts_energy"))
        pair_id = result.get("pair_id")
        if ts_atoms is None or ts_energy is None or pair_id is None:
            continue
        candidates.append(
            (ts_energy, ts_atoms.copy(), pair_id, validate_pair_id(pair_id), result)
        )
    return candidates


def _build_ts_edge_record(
    pair_id: str,
    minima_indices: tuple[int, int],
    result: dict[str, Any],
    minima: list | None,
) -> dict[str, Any]:
    """Serialize one connected-edge dict for unique-TS summaries and DB tagging."""
    raw_imag = result.get("n_imaginary_modes")
    edge: dict[str, Any] = {
        "pair_id": pair_id,
        "minima_indices": [int(minima_indices[0]), int(minima_indices[1])],
        "ts_energy": _finite_float_or_none(result.get("ts_energy")),
        "barrier_height": _finite_float_or_none(result.get("barrier_height")),
        "neb_converged": bool(result.get("neb_converged", False)),
        "n_imaginary_modes": int(raw_imag) if raw_imag is not None else None,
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
    return edge


def collect_ts_candidates_for_db(
    ts_results: list[dict[str, Any]],
    *,
    minima: list | None = None,
    require_first_order_saddle: bool = True,
) -> list[dict[str, Any]]:
    """Build un-deduplicated DB-tagging items when ``dedupe_ts=False`` and ``tag_ts_in_db=True``."""
    items: list[dict[str, Any]] = []
    for (
        energy,
        atoms,
        pair_id,
        minima_indices,
        result,
    ) in _collect_eligible_ts_candidates(
        ts_results, require_first_order_saddle=require_first_order_saddle
    ):
        raw_imag = result.get("n_imaginary_modes")
        items.append(
            {
                "pair_id": str(pair_id),
                "ts_energy": float(energy),
                "n_imaginary_modes": int(raw_imag) if raw_imag is not None else None,
                "connected_edges": [
                    _build_ts_edge_record(str(pair_id), minima_indices, result, minima)
                ],
                "_atoms_obj": atoms,
            }
        )
    return items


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
    """Deduplicate successful TS geometries globally and write unique ``.xyz`` files.

    Replaces the latest-run export under ``{output_dir}/final_unique_ts/`` for
    ``formula`` (pruning stale ``{formula}_ts_*.xyz`` files from previous runs
    at the same root while leaving per-run ``run_*/pair_*`` directories intact).
    """
    if path_key is not None:
        path_key = _validate_safe_id(path_key, "path_key")
    formula = path_key or get_cluster_formula(composition)
    if formula:
        formula = _validate_safe_id(formula, "path_key")

    candidates = _collect_eligible_ts_candidates(
        ts_results, require_first_order_saddle=require_first_order_saddle
    )

    final_dir = os.path.join(output_dir, "final_unique_ts")
    summary_path = os.path.join(final_dir, "final_unique_ts_summary.json")
    if not candidates:
        if os.path.isdir(final_dir):
            if formula:
                prune_stale_xyz_files(final_dir, f"{formula}_ts_", "*.xyz", keep=set())
            if os.path.isfile(summary_path):
                with contextlib.suppress(OSError):
                    os.unlink(summary_path)
        logger.info("No successful TSs to deduplicate for %s", formula)
        return []

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    mob_ts_syms = mobile_chemical_symbols(candidates[0][1], n_slab=n_slab)
    resolved_ts_e_tol = resolve_energy_tolerance(
        energy_tolerance,
        fmax=float((run_context or {}).get("neb_fmax") or DEFAULT_FMAX_THRESHOLD),
        n_mobile=max(1, len(mob_ts_syms)),
    )
    clusters = _cluster_ts_candidates_globally(
        candidates,
        resolved_ts_e_tol,
        similarity_tolerance,
        similarity_pair_cor_max,
        use_mic=surface_aware,
        n_slab=n_slab,
        blocks=blocks,
        component_weights=component_weights,
        cross_weight=cross_weight,
    )

    summary_list: list[dict[str, Any]] = []
    written_xyz: set[Path] = set()
    for rank, cluster in enumerate(clusters, 1):
        cluster_sorted = sorted(cluster, key=lambda c: (c[0], c[2]))
        seen_pair: set[str] = set()
        connected_edges: list[dict[str, Any]] = []
        for _energy, _atoms, pair_id, minima_indices, result in cluster_sorted:
            if pair_id not in seen_pair:
                seen_pair.add(pair_id)
                connected_edges.append(
                    _build_ts_edge_record(pair_id, minima_indices, result, minima)
                )
        connected_edges.sort(
            key=lambda e: (e["minima_indices"][0], e["minima_indices"][1])
        )

        energy, atoms, rep_pair_id, rep_minima_indices, result = cluster_sorted[0]
        pair_id = str(rep_pair_id)
        rep_indices_list = [int(rep_minima_indices[0]), int(rep_minima_indices[1])]
        atoms_clean = atoms.copy()
        if not surface_aware and not _is_periodic_or_surface_atoms(atoms_clean):
            atoms_clean.center()

        filename = (
            f"{formula}_ts_{rank:02d}.xyz"
            if len(connected_edges) > 1
            else f"{formula}_ts_{rank:02d}_pair_{pair_id}.xyz"
        )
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
            "connected_minima": sorted(
                {idx for e in connected_edges for idx in e["minima_indices"]}
            ),
            "filename": filepath,
            "neb_converged": bool(result.get("neb_converged", False)),
            "n_imaginary_modes": (
                int(raw_item_imag) if raw_item_imag is not None else None
            ),
            "_atoms_obj": atoms,
        }
        if result.get("ts_mechanism") is not None:
            item.update(
                {
                    "ts_mechanism": result.get("ts_mechanism"),
                    "ts_mode_core_weight": _finite_float_or_none(
                        result.get("ts_mode_core_weight")
                    ),
                    "ts_mode_adsorbate_weight": _finite_float_or_none(
                        result.get("ts_mode_adsorbate_weight")
                    ),
                }
            )
        if minima is not None:
            i, j = rep_indices_list
            item["minima_provenance"] = [
                minima_provenance_dict(minima, i),
                minima_provenance_dict(minima, j),
            ]
        summary_list.append(item)

    summary_data: dict[str, Any] = output_json_provenance(extra=run_context or {})
    summary_data.update(
        {
            "formula": formula,
            "unique_ts": [
                {k: v for k, v in item.items() if k != "_atoms_obj"}
                for item in summary_list
            ],
        }
    )
    if minima_base_dir is not None:
        summary_data["minima_base_dir"] = minima_base_dir
    atomic_write_json(summary_path, summary_data)
    if formula:
        prune_stale_xyz_files(final_dir, f"{formula}_ts_", "*.xyz", keep=written_xyz)
    logger.info(
        "Unique TS: %d structures in %s, summary %s",
        len(summary_list),
        final_dir,
        summary_path,
    )
    return summary_list
