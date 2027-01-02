"""Basin Hopping global optimization implementation for atomic clusters.

This module implements the Basin Hopping algorithm, a global optimization method
that explores the potential energy surface through iterative random moves and
local minimizations, with Metropolis acceptance criteria.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS
from ase.optimize.optimize import Optimizer
from tqdm import tqdm

from scgo.algorithms.partition_metadata import (
    extract_constraint_index_lists,
    ga_run_metadata_extras,
    maybe_apply_mobile_core_ads_tags,
)
from scgo.algorithms.search_context import (
    _extract_cached_forces,
    bootstrap_unrelaxed_seed_candidate,
    build_comparator_and_diversity,
    collect_run_minima,
    emit_search_timing,
    is_failed_relaxation,
    kill_candidate_if_present,
    open_search_db,
    precompute_static_constraint_lists,
    resolve_auto_search_budgets,
    resolve_exact_point_group,
    resolve_frozen_core_template,
    resolve_stored_constraint_lists,
    resolve_surface_search_partition,
    sort_minima_by_fitness,
    validate_and_resolve_run_context,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _expand_atomic_tag_zero,
    drag_attached_adsorbate_fragments,
)
from scgo.ase_ga_patches.mutations._operator_base import strip_parent_db_tags
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_SOFT_RELIEF_MAX_STEPS,
    project_steric_and_connectivity,
    seat_positions_onto_slab,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.constraints import prepare_atoms_for_local_relax
from scgo.constants import (
    DEFAULT_BH_MOVE_FRACTION,
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    is_auto_sentinel,
)
from scgo.database import setup_database
from scgo.database.sync import PRESET_HPC, database_retry
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    blmin_matrix,
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.constraints import attach_slab_constraints_from_surface_config
from scgo.symmetry.constraints import (
    attach_point_group_constraint,
    strip_point_group_constraints,
)
from scgo.symmetry.operators import (
    bh_uses_representative_moves,
    preserve_mutant_symmetry,
)
from scgo.symmetry.policy import resolve_active_point_group
from scgo.symmetry.representatives import (
    displace_core_representatives_along_free_axes,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    resolve_physical_mic,
    validate_cluster_adsorbate_targeting,
    validate_minimum_structure,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    set_fitness_in_atoms,
)
from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter
from scgo.utils.helpers import (
    calculator_detached,
    filter_unique_minima,
    perform_local_relaxation,
    resolve_energy_tolerance,
)
from scgo.utils.logging import (
    get_logger,
    log_debug_v,
    log_info_v,
    should_show_progress,
)
from scgo.utils.rng_helpers import ensure_rng_or_create
from scgo.utils.timing_report import accumulate_timing
from scgo.utils.validation import (
    extract_fixatoms_indices,
    validate_atoms,
    validate_calculator_attached,
    validate_in_choices,
    validate_in_range,
    validate_positive,
)

logger = get_logger(__name__)

_BH_MAX_ADSORBATE_MOVE_FRACTION: float = 0.25
_BH_DR_INIT_BOND_FRAC: float = 0.25
_BH_DR_MIN_BOND_FRAC: float = 0.08
_BH_DR_MAX_BOND_FRAC: float = 0.65
_BH_DR_SHRINK_FACTOR: float = 0.90
_BH_RM_LR_SCALE: float = 0.25
_BH_RM_LR_OFFSET: float = 4.0
_BH_TARGET_SAME_BASIN: float = 0.45
_BH_AUTO_TEMP_INIT: float = 0.25
_BH_UPHILL_DIFF_TOL: float = 1e-6
_BH_UPHILL_EMA_DECAY: float = 0.80
_BH_UPHILL_TEMP_SCALE: float = 1.25
_BH_AUTO_TEMP_MIN_DIVERSITY: float = 1e-3
_BH_AUTO_TEMP_MIN_ENERGY: float = 0.02
_BH_AUTO_TEMP_MAX: float = 5.0
_BH_BOLTZMANN_CLIP_MIN: float = -100.0


def _move_atoms(
    atoms: Atoms,
    dr: float,
    move_fraction: float = DEFAULT_BH_MOVE_FRACTION,
    move_strategy: str = "random",
    rng: np.random.Generator | None = None,
    movable_indices: list[int] | None = None,
    *,
    move_by_tag_groups: bool = False,
    recenter_com: bool = True,
    adsorbate_movable_indices: list[int] | None = None,
    adsorbate_dr: float | None = None,
    adsorbate_move_fraction: float | None = None,
    forces: np.ndarray | None = None,
) -> tuple[Atoms, str]:
    """Apply a random displacement to a subset of atoms (or rigid tag groups).

    Returns ``(moved_atoms, description)`` with 1-indexed moved atom indices.
    """
    atoms_new = copy_atoms(atoms)
    strip_parent_db_tags(atoms_new)
    rng = ensure_rng_or_create(rng)

    # Standalone default contract when movable_indices is inferred (None):
    # auto-disable COM recentering over FixAtoms so fixed atoms stay put.
    # bh_go always passes explicit movable_indices and recenter_com directly.
    if movable_indices is None:
        fixed_indices = extract_fixatoms_indices(atoms_new)
        movable_indices = [i for i in range(len(atoms_new)) if i not in fixed_indices]
        if fixed_indices:
            recenter_com = False

    if not movable_indices:
        return atoms_new, "Moved_atoms: none"

    ads_set = (
        {int(i) for i in adsorbate_movable_indices}
        if adsorbate_movable_indices is not None
        else set()
    )
    if (
        adsorbate_dr is not None
        and adsorbate_move_fraction is not None
        and bool(ads_set)
    ):
        use_split = True
        ads_dr_eff = float(adsorbate_dr)
        ads_frac_eff = float(adsorbate_move_fraction)
    else:
        use_split = False
        ads_dr_eff = 0.0
        ads_frac_eff = 0.0
    core_indices = [i for i in movable_indices if int(i) not in ads_set]
    ads_indices = [i for i in movable_indices if int(i) in ads_set]

    cached_forces = forces

    def _get_forces() -> np.ndarray:
        nonlocal cached_forces
        if cached_forces is None:
            cached_forces = np.asarray(atoms.get_forces(), dtype=float)
        return cached_forces

    def _select_by_force_or_random(
        pool: list[int],
        fraction: float,
        *,
        min_count: int,
        score_fn: Callable[[np.ndarray, list[int]], np.ndarray],
    ) -> list[int]:
        n_items = len(pool)
        if n_items == 0:
            return []
        n_to_move = min(n_items, max(min_count, int(n_items * fraction)))
        if move_strategy == "random":
            return list(rng.choice(pool, size=n_to_move, replace=False))
        if move_strategy in ("highest_force", "lowest_force"):
            order = np.argsort(score_fn(_get_forces(), pool))
            ordered = [pool[int(i)] for i in order]
            return (
                ordered[-n_to_move:]
                if move_strategy == "highest_force"
                else ordered[:n_to_move]
            )
        raise SCGOValidationError(f"Unknown move_strategy: {move_strategy}")

    positions = atoms_new.get_positions()
    cm = atoms_new.get_center_of_mass()
    disp = np.zeros_like(positions)
    indices_to_move: list[int] = []

    groups: dict[int, list[int]] = {}

    # Build (candidates, fraction, scale, is_group) pools. Tag-group pools move a
    # whole group rigidly (one shared displacement vector); atom pools move each
    # selected atom independently. Both cores and adsorbate share one apply loop.
    if move_by_tag_groups:
        tags = _expand_atomic_tag_zero(atoms_new.get_tags())
        for idx in movable_indices:
            groups.setdefault(int(tags[idx]), []).append(int(idx))
        group_ids = sorted(groups)
        if not group_ids:
            return atoms_new, "Moved_atoms: none"

        if use_split:
            ads_group_ids = [
                g for g in group_ids if any(int(i) in ads_set for i in groups[g])
            ]
            # In mixed core+adsorbate runs, tag 0 is the mutable core/mobile slab
            # (move atoms independently) while adsorbate tags >= 1 move rigidly.
            pools = [
                (core_indices, move_fraction, dr, False),
                (ads_group_ids, ads_frac_eff, ads_dr_eff, True),
            ]
        else:
            pools = [(group_ids, move_fraction, dr, True)]
    elif use_split and (core_indices or ads_indices):
        pools = [
            (core_indices, move_fraction, dr, False),
            (ads_indices, ads_frac_eff, ads_dr_eff, False),
        ]
    else:
        pools = [(list(movable_indices), move_fraction, dr, False)]

    def _group_force_scores(f_arr: np.ndarray, pool: list[int]) -> np.ndarray:
        return np.array(
            [float(np.mean(np.linalg.norm(f_arr[groups[g]], axis=1))) for g in pool],
            dtype=float,
        )

    def _atom_force_scores(f_arr: np.ndarray, pool: list[int]) -> np.ndarray:
        return np.linalg.norm(f_arr[pool], axis=1)

    for candidates, fraction, scale, is_group in pools:
        if is_group:
            chosen_groups = _select_by_force_or_random(
                candidates, fraction, min_count=1, score_fn=_group_force_scores
            )
            for group_id in chosen_groups:
                group_indices = groups[group_id]
                disp[group_indices, :] = scale * rng.uniform(-1.0, 1.0, 3)
                indices_to_move.extend(group_indices)
        else:
            chosen = _select_by_force_or_random(
                candidates,
                fraction,
                min_count=1 if len(candidates) == 1 else 2,
                score_fn=_atom_force_scores,
            )
            if chosen:
                disp[chosen, :] = rng.uniform(-1.0, 1.0, (len(chosen), 3)) * scale
                indices_to_move.extend(chosen)

    if not indices_to_move:
        return atoms_new, "Moved_atoms: none"

    pos = positions + disp
    if recenter_com:
        masses = atoms_new.get_masses()
        pos += cm - (masses @ pos) / float(np.sum(masses))
    atoms_new.set_positions(pos, apply_constraint=False)

    moved_indices_str = ",".join(str(i + 1) for i in sorted(indices_to_move))
    # Bracket the index list so ASE DB does not reject a bare numeric
    # ``description`` value (e.g. single-atom ``Moved_atoms: 1``).
    return atoms_new, f"Moved_atoms: [{moved_indices_str}]"


@dataclass(slots=True)
class _BHState:
    """Compact run context and mutable walk state shared by BH helpers."""

    da: Any
    calculator: Any
    optimizer: type[Optimizer]
    fmax: float
    niter_local_relaxation: int
    move_fraction: float
    move_strategy: str
    system_type: SystemType
    policy: Any
    surface_config: SurfaceSystemConfig | None
    n_slab: int
    n_frozen_prefix: int
    movable_indices: list[int]
    ads_movable: list[int]
    adsorbate_definition: AdsorbateDefinition | None
    adsorbate_fragment_template: AdsorbatesInput | None
    freeze_adsorbate_internal_geometry: bool
    freeze_core_geometry: bool
    validation: StructureValidationPolicy
    exact_pg: str | None
    blmin: dict[Any, float]
    physical_mic: bool
    fitness_strategy: str
    diversity_scorer: Any
    comparator: Any
    resolved_energy_tol: float
    deduplicate: bool
    dr_is_auto: bool
    dr_bounds: tuple[float, float]
    temp_is_auto: bool
    static_run_metadata: dict[str, Any]
    static_fix_atoms_indices: list[int]
    static_fix_bond_lengths_pairs: list[list[int]] | None
    run_id: str | None
    verbosity: int
    rng: np.random.Generator
    timing_opts: dict[str, Any]
    timings: dict[str, Any]
    counters: dict[str, int]
    per_iteration: list[dict[str, Any]] | None
    req_tables: tuple[np.ndarray | None, np.ndarray | None]
    a_current: Atoms
    e_current: float = 0.0
    fitness_current: float = 0.0
    current_forces: np.ndarray | None = None
    dr_base: float = 0.0
    temp_val: float = 0.0
    uphill_ema: float | None = None
    current_is_eligible: bool = True


def _apply_bh_frozen_core(
    atoms: Atoms,
    movable_indices: list[int],
    surface_mode: bool,
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
    reference_core: Atoms | None,
    calculator: Any,
    optimizer: type[Optimizer],
    fmax: float,
    niter_local_relaxation: int,
) -> list[int]:
    """Seat frozen core template onto ``atoms``, drag adsorbates, and narrow ``movable_indices``."""
    eff_slab = n_slab if surface_mode else 0
    if surface_mode and surface_config is None and eff_slab > 0:
        raise SCGOValidationError(
            "surface_mode=True with n_slab > 0 requires surface_config so slab "
            "FixAtoms constraints are attached"
        )

    def _relax_bare_core(core_syms: list[str]) -> tuple[float, Atoms]:
        n_c = len(core_syms)
        bare = atoms[: eff_slab + n_c].copy()
        if surface_mode and surface_config is not None and eff_slab > 0:
            attach_slab_constraints_from_surface_config(bare, surface_config)
        energy = perform_local_relaxation(
            bare,
            calculator,
            optimizer,
            fmax,
            niter_local_relaxation,
            center_after_relax=False,
            surface_mode=surface_mode,
            n_slab=eff_slab,
            preserve_frame=True,
            assign_penalty_on_non_finite=False,
        )
        return energy, bare[eff_slab : eff_slab + n_c]

    core_template = resolve_frozen_core_template(
        reference_core=reference_core,
        adsorbate_definition=adsorbate_definition,
        surface_mode=surface_mode,
        slab_ref=surface_config.slab if surface_config is not None else None,
        relax_bare_core=_relax_bare_core,
        skip_single_atom_relax=True,
    )
    n_core = (
        len(adsorbate_definition.core_symbols)
        if adsorbate_definition is not None
        else 0
    )
    if core_template is not None:
        orig_pos = atoms.get_positions()
        pos = orig_pos.copy()
        pos[eff_slab : eff_slab + n_core] = core_template.get_positions()
        core_mask = np.zeros(len(atoms), dtype=bool)
        core_mask[eff_slab : eff_slab + n_core] = True
        frag_mask = np.zeros(len(atoms), dtype=bool)
        frag_mask[eff_slab + n_core :] = True
        drag_attached_adsorbate_fragments(
            orig_pos,
            pos,
            atoms.get_tags(),
            core_mask,
            cell=atoms.cell,
            pbc=atoms.pbc,
            use_mic=bool(surface_mode) and bool(np.any(atoms.pbc)),
            fragment_mask=frag_mask,
        )
        atoms.set_positions(pos, apply_constraint=False)
    narrowed = [i for i in movable_indices if i >= eff_slab + n_core]
    if not narrowed:
        raise SCGOValidationError(
            "freeze_core_geometry=True left no movable adsorbate atoms in bh_go."
        )
    return narrowed


def _project_bh_geometry(st: _BHState, candidate: Atoms) -> None:
    """Project clashing/disconnected BH candidate onto feasible steric manifold in-place."""
    if st.exact_pg is not None or not st.movable_indices:
        return
    pos_all, num_all = candidate.get_positions(), candidate.get_atomic_numbers()
    slab_prefix = candidate[: st.n_frozen_prefix] if st.n_frozen_prefix > 0 else None
    normal_axis = int(st.surface_config.surface_normal_axis) if st.surface_config else 2
    cf = st.validation.connectivity_factor
    if cf is None:
        raise SCGOValidationError("Missing connectivity_factor.")
    req_matrix, slab_req = st.req_tables
    proj_mob = project_steric_and_connectivity(
        pos_all[st.n_frozen_prefix :],
        num_all[st.n_frozen_prefix :],
        st.blmin,
        cell=candidate.get_cell(),
        pbc=candidate.get_pbc(),
        tags=candidate.get_tags()[st.n_frozen_prefix :],
        use_tags=bool(st.freeze_adsorbate_internal_geometry),
        split_tag_zero=True,
        movable_mask=None,
        slab=slab_prefix,
        test_dist_to_slab=st.n_frozen_prefix > 0,
        use_mic=st.physical_mic,
        check_connectivity=not st.policy.uses_surface and not st.freeze_core_geometry,
        connectivity_factor=cf,
        surface_normal_axis=normal_axis,
        max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
        rng=st.rng,
        req_matrix=req_matrix,
        req_cross_mov=slab_req,
    )
    if (
        st.policy.uses_surface
        and not st.policy.slab_is_search_target
        and not st.freeze_core_geometry
        and slab_prefix is not None
    ):
        proj_mob = seat_positions_onto_slab(
            proj_mob,
            num_all[st.n_frozen_prefix :],
            slab_prefix,
            st.blmin,
            connectivity_factor=cf,
            surface_normal_axis=normal_axis,
            movable_mask=None,
            slab_req_matrix=slab_req,
        )
    pos_all[st.n_frozen_prefix :] = proj_mob
    candidate.set_positions(pos_all, apply_constraint=False)


def _propose_bh_trial(st: _BHState) -> tuple[Atoms, str] | None:
    """Propose, project, and symmetry-preserve one BH trial structure."""
    n_slab_sym = st.n_slab if st.policy.uses_surface else 0
    n_core_sym = (
        int(st.adsorbate_definition.n_core)
        if st.adsorbate_definition is not None
        else None
    )
    move_dr, move_frac = st.dr_base, st.move_fraction
    ads_dr: float | None = None
    ads_frac: float | None = None
    ads_idx: list[int] | None = None
    if st.policy.has_adsorbate and st.ads_movable:
        s_dr = st.dr_base * st.policy.adsorbate_move_scale
        s_frac = min(st.move_fraction, _BH_MAX_ADSORBATE_MOVE_FRACTION)
        if len(st.ads_movable) < len(st.movable_indices):
            ads_dr, ads_frac, ads_idx = s_dr, s_frac, st.ads_movable
        else:
            move_dr, move_frac = s_dr, s_frac

    if bh_uses_representative_moves(
        system_type=st.system_type,
        target_point_group=st.validation.target_point_group,
        atoms=st.a_current,
    ):
        moved = displace_core_representatives_along_free_axes(
            st.a_current,
            st.rng,
            strength=move_dr,
            move_frac=move_frac,
            n_slab=n_slab_sym,
            n_core=n_core_sym,
            adsorbate_definition=st.adsorbate_definition,
            tol=st.validation.symmetry_tol,
            point_group=resolve_active_point_group(st.validation.target_point_group),
        )
        if moved is None:
            return None
        cand_trial, desc = moved, "Moved_atoms: symmetry_representatives"
    else:
        if st.current_forces is None and st.move_strategy in (
            "highest_force",
            "lowest_force",
        ):
            st.current_forces = np.asarray(st.a_current.get_forces(), dtype=float)
        cand_trial, desc = _move_atoms(
            st.a_current,
            move_dr,
            move_frac,
            move_strategy=st.move_strategy,
            rng=st.rng,
            movable_indices=st.movable_indices,
            move_by_tag_groups=st.freeze_adsorbate_internal_geometry,
            recenter_com=not st.policy.uses_surface and not st.freeze_core_geometry,
            adsorbate_movable_indices=ads_idx,
            adsorbate_dr=ads_dr,
            adsorbate_move_fraction=ads_frac,
            forces=st.current_forces,
        )
        _project_bh_geometry(st, cand_trial)

    preserved = preserve_mutant_symmetry(
        cand_trial,
        system_type=st.system_type,
        target_point_group=st.validation.target_point_group,
        symmetry_tol=st.validation.symmetry_tol,
        symmetry_rmsd_max=st.validation.symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=st.adsorbate_definition,
    )
    return None if preserved is None else (preserved, desc)


def _adapt_bh_step_and_temperature(
    st: _BHState,
    *,
    iteration: int,
    a_trial: Atoms,
    e_trial: float,
    fitness_trial: float,
) -> bool:
    """Apply Robbins-Monro ``dr`` adaptation, EMA temperature scaling, and Metropolis test."""
    if st.dr_is_auto:
        same_basin = abs(
            e_trial - st.e_current
        ) <= st.resolved_energy_tol and st.comparator.looks_like(a_trial, st.a_current)
        rm_lr = _BH_RM_LR_SCALE / ((iteration + _BH_RM_LR_OFFSET) ** 0.5)
        st.dr_base = float(
            np.clip(
                st.dr_base
                * np.exp(
                    rm_lr * ((1.0 if same_basin else 0.0) - _BH_TARGET_SAME_BASIN)
                ),
                *st.dr_bounds,
            )
        )

    if fitness_trial > st.fitness_current:
        log_debug_v(
            logger,
            "Iteration %d: Accepting (fitness improved: %.4f → %.4f)",
            iteration,
            st.fitness_current,
            fitness_trial,
            verbosity=st.verbosity,
        )
        return True

    fitness_diff = fitness_trial - st.fitness_current
    if st.temp_is_auto and fitness_diff < -_BH_UPHILL_DIFF_TOL:
        uphill_mag = abs(float(fitness_diff))
        st.uphill_ema = (
            uphill_mag
            if st.uphill_ema is None
            else _BH_UPHILL_EMA_DECAY * st.uphill_ema
            + (1.0 - _BH_UPHILL_EMA_DECAY) * uphill_mag
        )
        auto_temp_min = (
            _BH_AUTO_TEMP_MIN_DIVERSITY
            if st.fitness_strategy == FitnessStrategy.DIVERSITY
            else _BH_AUTO_TEMP_MIN_ENERGY
        )
        st.temp_val = float(
            np.clip(
                _BH_UPHILL_TEMP_SCALE * st.uphill_ema, auto_temp_min, _BH_AUTO_TEMP_MAX
            )
        )
    if st.temp_val <= 0.0:
        return False

    acceptance_prob = float(
        np.exp(np.clip(fitness_diff / st.temp_val, _BH_BOLTZMANN_CLIP_MIN, 0.0))
    )
    accept = bool(st.rng.random() < acceptance_prob)
    log_debug_v(
        logger,
        "Iteration %d: Metropolis test "
        "(fitness_diff: %.4f, acceptance_prob: %.4f, accept: %s)",
        iteration,
        fitness_diff,
        acceptance_prob,
        accept,
        verbosity=st.verbosity,
    )
    return accept


def _prep_bh_relax_frame(st: _BHState, structure: Atoms) -> Atoms:
    return prepare_atoms_for_local_relax(
        structure,
        surface_mode=st.policy.uses_surface,
        surface_config=st.surface_config,
        n_slab=st.n_slab if st.policy.uses_surface else 0,
        freeze_adsorbate_internal_geometry=st.freeze_adsorbate_internal_geometry,
        freeze_core_geometry=st.freeze_core_geometry,
        adsorbate_definition=st.adsorbate_definition,
        adsorbate_fragment_templates=st.adsorbate_fragment_template,
    )


def _attach_bh_exact_pg(st: _BHState, structure: Atoms) -> bool:
    if st.exact_pg is None:
        return True
    try:
        attach_point_group_constraint(
            structure,
            point_group=st.exact_pg,
            tol=st.validation.symmetry_tol,
            n_slab=st.n_slab if st.policy.uses_surface else 0,
            n_core=(
                int(st.adsorbate_definition.n_core)
                if st.adsorbate_definition is not None
                else None
            ),
            adsorbate_definition=st.adsorbate_definition,
        )
    except SCGOValidationError:
        return False
    return True


def _validate_bh_structure(
    st: _BHState, structure: Atoms, *, rewrite_point_group: bool
) -> SCGOValidationError | None:
    try:
        validate_minimum_structure(
            structure,
            system_type=st.system_type,
            surface_config=st.surface_config,
            n_slab=st.n_slab if st.policy.uses_surface else None,
            adsorbate_definition=st.adsorbate_definition,
            validation=st.validation,
            rewrite_point_group=rewrite_point_group,
        )
    except SCGOValidationError as exc:
        return exc
    return None


def _relax_bh_structure(st: _BHState, structure: Atoms) -> float:
    try:
        return perform_local_relaxation(
            structure,
            st.calculator,
            st.optimizer,
            st.fmax,
            st.niter_local_relaxation,
            center_after_relax=not st.policy.uses_surface
            and not st.freeze_core_geometry,
            surface_mode=st.policy.uses_surface,
            n_slab=st.n_slab,
            preserve_frame=st.freeze_core_geometry,
            assign_penalty_on_non_finite=False,
        )
    finally:
        if st.exact_pg is not None:
            strip_point_group_constraints(structure)


def _store_bh_relaxed(
    st: _BHState, structure: Atoms, energy: float, *, ga_eligible: bool
) -> tuple[float, float]:
    """Tag, score, and persist a relaxed BH structure; return ``(fitness, write_s)``."""
    fix_atoms, fix_bonds = resolve_stored_constraint_lists(
        structure,
        static_fix_atoms_indices=st.static_fix_atoms_indices,
        static_fix_bond_lengths_pairs=st.static_fix_bond_lengths_pairs,
        freeze_adsorbate_internal_geometry=st.freeze_adsorbate_internal_geometry,
        surface_mode=bool(st.policy.uses_surface),
        n_slab=st.n_slab,
        adsorbate_definition=st.adsorbate_definition,
        allow_dynamic_bond_fallback=ga_eligible,
    )
    set_tags(
        structure,
        extinct=0,
        ga_eligible=ga_eligible,
        **st.static_run_metadata,
        fix_atoms_indices_json=fix_atoms,
        fix_bond_lengths_pairs_json=fix_bonds,
        **({"run_id": st.run_id} if st.run_id is not None else {}),
    )
    fitness = calculate_fitness(
        energy=energy,
        atoms=structure,
        strategy=st.fitness_strategy,
        diversity_scorer=st.diversity_scorer,
    )
    set_fitness_in_atoms(structure, fitness, st.fitness_strategy)
    t0 = perf_counter()
    database_retry(lambda: st.da.add_relaxed_step(structure), config=PRESET_HPC)
    return fitness, perf_counter() - t0


def _reject_bh_trial(
    st: _BHState,
    cand: Atoms | None = None,
    msg: str | None = None,
    *msg_args: Any,
    warn: bool = False,
) -> None:
    st.counters["rejected_invalid"] += 1
    if st.dr_is_auto:
        st.dr_base = float(np.clip(st.dr_base * _BH_DR_SHRINK_FACTOR, *st.dr_bounds))
    if cand is not None:
        kill_candidate_if_present(st.da, cand)
    if msg is not None:
        if warn:
            logger.warning(msg, *msg_args)
        else:
            log_debug_v(logger, msg, *msg_args, verbosity=st.verbosity)


def _run_bh_iteration(st: _BHState, iteration: int) -> None:
    """Execute one propose -> validate -> relax -> Metropolis BH iteration."""
    dt_ins = 0.0
    dt_rel = 0.0
    dt_w = 0.0
    try:
        proposed = _propose_bh_trial(st)
        if proposed is None:
            _reject_bh_trial(st)
            return
        cand_trial, desc = proposed
        a_trial = _prep_bh_relax_frame(st, cand_trial)
        if st.run_id is not None:
            set_tags(a_trial, run_id=st.run_id)
        if fails_fast_geometric_prefilter(
            a_trial, st.blmin, n_slab=st.n_frozen_prefix, use_mic=st.physical_mic
        ):
            _reject_bh_trial(st)
            return
        invalid_pre = _validate_bh_structure(st, a_trial, rewrite_point_group=True)
        if invalid_pre is not None:
            msg = "Iteration %d: rejecting pre-relax trial structure (%s)"
            _reject_bh_trial(st, None, msg, iteration, invalid_pre)
            return
        if not _attach_bh_exact_pg(st, a_trial):
            msg = "Iteration %d: rejecting trial (cannot attach point-group projection)"
            _reject_bh_trial(st, None, msg, iteration)
            return

        # PointGroupProjection cannot serialize to ASE DB; hold it across insert.
        saved_pg = list(a_trial.constraints) if st.exact_pg is not None else None
        if st.exact_pg is not None:
            strip_point_group_constraints(a_trial)
        t_ins0 = perf_counter()
        database_retry(
            lambda: st.da.add_unrelaxed_candidate(a_trial, description=desc),
            config=PRESET_HPC,
        )
        dt_ins = perf_counter() - t_ins0
        accumulate_timing(st.timings, "offspring_unrelaxed_insert_s", dt_ins)
        if saved_pg is not None:
            a_trial.set_constraint(saved_pg)

        t_rel0 = perf_counter()
        e_trial = _relax_bh_structure(st, a_trial)
        dt_rel = perf_counter() - t_rel0
        accumulate_timing(st.timings, "offspring_local_relaxation_s", dt_rel)
        if is_failed_relaxation(e_trial, a_trial):
            msg = "Iteration %d: rejecting trial with failed/non-finite relaxation output (energy=%r)"
            _reject_bh_trial(st, a_trial, msg, iteration, e_trial, warn=True)
            return
        invalid = _validate_bh_structure(st, a_trial, rewrite_point_group=False)
        if invalid is not None:
            msg = "Iteration %d: rejecting invalid trial structure (%s)"
            _reject_bh_trial(st, a_trial, msg, iteration, invalid)
            return
        fitness_trial, dt_w = _store_bh_relaxed(st, a_trial, e_trial, ga_eligible=True)
        accumulate_timing(st.timings, "offspring_relaxed_write_s", dt_w)

        if _adapt_bh_step_and_temperature(
            st,
            iteration=iteration,
            a_trial=a_trial,
            e_trial=e_trial,
            fitness_trial=fitness_trial,
        ):
            st.counters["accepted"] += 1
            st.current_forces = _extract_cached_forces(a_trial, prefer_constrained=True)
            st.a_current = copy_atoms(a_trial)
            st.a_current.calc = st.calculator  # copy_atoms() drops calc
            st.e_current = e_trial
            st.fitness_current = fitness_trial
            st.current_is_eligible = True
    finally:
        if st.per_iteration is not None:
            st.per_iteration.append(
                {
                    "iteration": int(iteration),
                    "timings_s": {
                        "unrelaxed_insert_s": dt_ins,
                        "local_relaxation_s": dt_rel,
                        "relaxed_write_s": dt_w,
                    },
                }
            )


def _finalize_bh_minima(
    st: _BHState, *, early_abort: bool = False
) -> list[tuple[float, Atoms]]:
    """Collect, deduplicate, sort BH minima and emit run timing summary."""
    extra: dict[str, Any] = {"counters": st.counters}
    if st.per_iteration is not None:
        extra["per_iteration"] = st.per_iteration
    result_minima: list[tuple[float, Atoms]] = []
    if not early_abort:
        all_minima = collect_run_minima(st.da, run_id=st.run_id)
        result_minima = all_minima
        if all_minima:
            result_minima = (
                filter_unique_minima(
                    all_minima,
                    st.resolved_energy_tol,
                    comparer=st.comparator,
                    fmax=st.fmax,
                )
                if st.deduplicate
                else all_minima
            )
            sort_minima_by_fitness(
                result_minima,
                st.fitness_strategy,
                logger,
                verbosity=st.verbosity,
                diversity_scorer=st.diversity_scorer,
            )
    local_relax_s = float(st.timings.get("initial_local_relaxation_s", 0.0)) + float(
        st.timings.get("offspring_local_relaxation_s", 0.0)
    )
    emit_search_timing(
        backend="basin_hopping",
        kind="bh",
        profile_timings=st.timings,
        extra_payload=extra,
        log=logger,
        verbosity=st.verbosity,
        extra_timings={"local_relaxation_s": local_relax_s},
        **st.timing_opts,
    )
    return result_minima


def bh_go(
    atoms: Atoms,
    output_dir: str,
    niter: int | str = 100,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    niter_local_relaxation: int | str = DEFAULT_LOCAL_RELAX_STEPS,
    optimizer: type[Optimizer] = LBFGS,
    dr: float | str = "auto",
    move_fraction: float = DEFAULT_BH_MOVE_FRACTION,
    move_strategy: str = "random",
    temperature: float | str = "auto",
    deduplicate: bool = True,
    energy_tolerance: float | str = "auto",
    comparator_tol: float = DEFAULT_COMPARATOR_TOL,
    comparator_pair_cor_max: float | str | None = "auto",
    comparator_n_top: int | None = None,
    comparator_component_weights: dict[str, float] | None = None,
    comparator_cross_weight: float = DEFAULT_CROSS_WEIGHT,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    fitness_strategy: str = "low_energy",
    diversity_reference_db: str | None = None,
    diversity_max_references: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
    diversity_update_interval: int = DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    surface_config: SurfaceSystemConfig | None = None,
    n_slab: int = 0,
    system_type: SystemType = "gas_cluster",
    adsorbate_definition: AdsorbateDefinition | None = None,
    write_timing_json: bool = False,
    detailed_timing: bool = False,
    timing_output_dir: str | None = None,
    timing_collector: list[dict[str, Any]] | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    enforce_adsorbate_subgraph_integrity: bool = True,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    go_target_mode: str = "any",
    reference_core: Atoms | None = None,
    adsorbate_fragment_template: AdsorbatesInput | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    db_enable_expression_indexes: bool = True,
    *,
    rng: np.random.Generator,
) -> list[tuple[float, Atoms]]:
    """Basin Hopping global optimization for a single trial.

    Returns a list of ``(energy, Atoms)`` local minima (deduplicated when
    ``deduplicate=True``, sorted by fitness for non-``low_energy`` strategies).
    """
    validate_atoms(atoms)
    # Fail fast on malformed FixBondLengths constraints before starting relaxations.
    extract_constraint_index_lists(atoms)
    calculator = validate_calculator_attached(atoms, "basin hopping")
    atoms = copy_atoms(atoms)
    atoms.calc = calculator
    validate_positive("fmax", fmax, strict=True)
    run_ctx = validate_and_resolve_run_context(
        system_type=system_type,
        surface_config=surface_config,
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        fitness_strategy=fitness_strategy,
        diversity_update_interval=diversity_update_interval,
    )
    policy, fitness_strategy = run_ctx.policy, run_ctx.fitness_strategy
    all_symbols = list(atoms.get_chemical_symbols())
    niter, niter_local_relaxation, _ = resolve_auto_search_budgets(
        algorithm="bh",
        niter=niter,
        niter_local_relaxation=niter_local_relaxation,
        composition=all_symbols,
        system_type=system_type,
        fmax=float(fmax),
        surface_config=surface_config,
        adsorbate_definition=adsorbate_definition,
        n_slab=n_slab,
    )
    dr_is_auto, temp_is_auto = is_auto_sentinel(dr), is_auto_sentinel(temperature)
    if not dr_is_auto:
        validate_positive("dr", dr, strict=True)  # type: ignore[arg-type]
    if not temp_is_auto:
        validate_positive("temperature", temperature, strict=False)  # type: ignore[arg-type]
    validate_positive("move_fraction", move_fraction, strict=True)
    validate_in_range("move_fraction", move_fraction, 0.0, 1.0)
    validate_in_choices(
        "move_strategy", move_strategy, ["random", "highest_force", "lowest_force"]
    )
    surface_mode = policy.uses_surface
    part_plan = resolve_surface_search_partition(
        system_type=system_type,
        policy=policy,
        surface_config=surface_config,
        composition=(),
        adsorbate_definition=adsorbate_definition,
        n_slab=n_slab,
        atoms=atoms,
    )
    n_slab = part_plan.n_slab
    movable_indices = list(range(part_plan.n_fixed, len(atoms)))
    if surface_mode and not movable_indices:
        raise SCGOValidationError(
            "Surface system has no movable atoms for basin hopping."
        )
    n_top_uniqueness = len(movable_indices)
    maybe_apply_mobile_core_ads_tags(
        atoms,
        n_slab if surface_mode else 0,
        part_plan.deposit_composition,
        adsorbate_definition,
        system_type,
    )
    validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=go_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        reference_core=reference_core,
        param_prefix="go",
        global_optimizer="bh",
    )
    if freeze_core_geometry:
        movable_indices = _apply_bh_frozen_core(
            atoms,
            movable_indices,
            surface_mode,
            surface_config,
            n_slab,
            adsorbate_definition,
            reference_core,
            calculator,
            optimizer,
            fmax,
            niter_local_relaxation,
        )

    comparator, diversity_scorer = build_comparator_and_diversity(
        atoms=atoms,
        system_type=system_type,
        surface_config=surface_config,
        adsorbate_definition=adsorbate_definition,
        comparator_tol=comparator_tol,
        comparator_pair_cor_max=comparator_pair_cor_max,
        comparator_component_weights=comparator_component_weights,
        comparator_cross_weight=comparator_cross_weight,
        comparator_n_top=comparator_n_top,
        n_top_default=n_top_uniqueness,
        mobile_composition=part_plan.search_composition,
        fitness_strategy=fitness_strategy,
        diversity_reference_db=diversity_reference_db,
        diversity_max_references=diversity_max_references,
        output_dir=output_dir,
        verbosity=verbosity,
        logger=logger,
    )

    db_preexisted = not clean and (Path(output_dir).resolve() / "bh_go.db").exists()
    with calculator_detached(atoms):
        da = setup_database(
            output_dir,
            "bh_go.db",
            atoms,
            initial_candidate=None if db_preexisted else atoms,
            remove_existing=clean,
            enable_expression_indexes=db_enable_expression_indexes,
            run_id=run_id,
        )

    with open_search_db(da):
        a_current = bootstrap_unrelaxed_seed_candidate(
            da, atoms, db_preexisted=db_preexisted, run_id=run_id
        )
        n_frozen_prefix = int(movable_indices[0]) if movable_indices else 0
        all_nums = a_current.get_atomic_numbers()
        blmin = build_blmin_from_zs(
            sorted({int(z) for z in all_nums}),
            ratio=BLMIN_RATIO_DEFAULT,
        )
        d_cov = mean_covalent_bond_length(
            [all_symbols[i] for i in movable_indices]
            if movable_indices
            else part_plan.search_composition
        )
        tags = a_current.get_tags()
        mob_nums = all_nums[n_frozen_prefix:]
        slab_req = (
            blmin_matrix(mob_nums, blmin, all_nums[:n_frozen_prefix])
            if n_frozen_prefix > 0 and len(mob_nums) > 0
            else None
        )
        static_fix_atoms, static_fix_bonds = precompute_static_constraint_lists(
            surface_mode=bool(policy.uses_surface),
            surface_config=surface_config,
            n_slab=n_slab,
            freeze_core_geometry=freeze_core_geometry,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_templates=adsorbate_fragment_template,
        )
        st = _BHState(
            da=da,
            calculator=calculator,
            optimizer=optimizer,
            fmax=fmax,
            niter_local_relaxation=niter_local_relaxation,
            move_fraction=move_fraction,
            move_strategy=move_strategy,
            system_type=system_type,
            policy=policy,
            surface_config=surface_config,
            n_slab=n_slab,
            n_frozen_prefix=n_frozen_prefix,
            movable_indices=movable_indices,
            ads_movable=[i for i in movable_indices if int(tags[i]) > 0],
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_template=adsorbate_fragment_template,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            validation=StructureValidationPolicy(
                connectivity_factor=run_ctx.connectivity_factor,
                cluster_adsorbate_config=cluster_adsorbate_config,
                allow_cluster_fragmentation=allow_cluster_fragmentation,
                allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
                enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
                n_slab_deposit=part_plan.n_slab_deposit,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
            ),
            exact_pg=resolve_exact_point_group(system_type, target_point_group),
            blmin=blmin,
            physical_mic=resolve_physical_mic(system_type, surface_config),
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
            comparator=comparator,
            resolved_energy_tol=resolve_energy_tolerance(
                energy_tolerance, fmax=fmax, n_mobile=len(movable_indices)
            ),
            deduplicate=deduplicate,
            dr_is_auto=dr_is_auto,
            dr_bounds=(_BH_DR_MIN_BOND_FRAC * d_cov, _BH_DR_MAX_BOND_FRAC * d_cov),
            temp_is_auto=temp_is_auto,
            static_run_metadata=ga_run_metadata_extras(
                surface_config,
                n_slab,
                system_type,
                part_plan.deposit_composition,
                adsorbate_definition=adsorbate_definition,
            ),
            static_fix_atoms_indices=static_fix_atoms,
            static_fix_bond_lengths_pairs=static_fix_bonds,
            run_id=run_id,
            verbosity=verbosity,
            rng=rng,
            timing_opts={
                "profile_t0": perf_counter(),
                "output_dir": output_dir,
                "timing_output_dir": timing_output_dir,
                "write_timing_json": write_timing_json,
                "timing_collector": timing_collector,
            },
            timings={},
            counters={"niter": int(niter), "accepted": 0, "rejected_invalid": 0},
            per_iteration=[] if detailed_timing else None,
            req_tables=(
                blmin_matrix(mob_nums, blmin) if len(mob_nums) > 0 else None,
                slab_req,
            ),
            a_current=a_current,
            dr_base=_BH_DR_INIT_BOND_FRAC * d_cov if dr_is_auto else float(dr),
            temp_val=_BH_AUTO_TEMP_INIT if temp_is_auto else float(temperature),
        )

        if fails_fast_geometric_prefilter(
            st.a_current, blmin, n_slab=n_frozen_prefix, use_mic=st.physical_mic
        ):
            _project_bh_geometry(st, st.a_current)
        st.a_current = _prep_bh_relax_frame(st, st.a_current)
        abort_msg: str | None = None
        if not _attach_bh_exact_pg(st, st.a_current):
            abort_msg = "bh_go rejecting run: cannot attach point-group projection to the initial seed."
        else:
            t_rel0 = perf_counter()
            st.e_current = _relax_bh_structure(st, st.a_current)
            st.timings["initial_local_relaxation_s"] = perf_counter() - t_rel0
            if is_failed_relaxation(st.e_current, st.a_current):
                abort_msg = f"bh_go aborting run: initial seed relaxation produced failed/non-finite output (energy={st.e_current!r})."
        if abort_msg is not None:
            kill_candidate_if_present(da, st.a_current)
            logger.warning("%s", abort_msg)
            return _finalize_bh_minima(st, early_abort=True)

        st.current_forces = _extract_cached_forces(
            st.a_current, prefer_constrained=True
        )
        seed_err = _validate_bh_structure(st, st.a_current, rewrite_point_group=False)
        if seed_err is not None:
            logger.warning(
                "Initial relaxed seed fails structural gate (%s); proceeding "
                "with it as the starting structure but excluding it from "
                "returned minima.",
                seed_err,
            )
        st.current_is_eligible = seed_err is None
        st.fitness_current, st.timings["initial_relaxed_write_s"] = _store_bh_relaxed(
            st, st.a_current, st.e_current, ga_eligible=st.current_is_eligible
        )
        st.a_current.calc = st.calculator
        log_info_v(
            logger,
            "Starting Basin Hopping with fitness_strategy='%s' "
            "(initial energy: %.4f eV, fitness: %.4f)",
            fitness_strategy,
            st.e_current,
            st.fitness_current,
            verbosity=verbosity,
        )

        last_ref_added_key: tuple[Any, int] | None = None
        for iteration in tqdm(
            range(niter),
            desc=f"  BH iterations for {len(atoms)} atoms",
            disable=not should_show_progress(verbosity),
        ):
            _run_bh_iteration(st, iteration)
            if (
                fitness_strategy == FitnessStrategy.DIVERSITY
                and diversity_scorer is not None
                and st.current_is_eligible
                and (iteration + 1) % diversity_update_interval == 0
            ):
                cur_ref_key = (
                    st.a_current.info.get("confid"),
                    int(st.counters["accepted"]),
                )
                if cur_ref_key != last_ref_added_key:
                    diversity_scorer.add_reference(st.a_current)
                    last_ref_added_key = cur_ref_key
                    st.fitness_current = calculate_fitness(
                        energy=st.e_current,
                        atoms=st.a_current,
                        strategy=fitness_strategy,
                        diversity_scorer=diversity_scorer,
                    )
                    log_debug_v(
                        logger,
                        "Updated reference structures (total: %d)",
                        len(diversity_scorer),
                        verbosity=verbosity,
                    )

        return _finalize_bh_minima(st)
