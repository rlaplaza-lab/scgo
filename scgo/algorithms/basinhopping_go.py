"""Basin Hopping global optimization implementation for atomic clusters.

This module implements the Basin Hopping algorithm, a global optimization method
that explores the potential energy surface through iterative random moves and
local minimizations, with Metropolis acceptance criteria.
"""

from __future__ import annotations

from collections.abc import Callable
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
    collect_run_minima,
    emit_search_timing,
    is_failed_relaxation,
    kill_candidate_if_present,
    open_search_db,
    resolve_auto_search_budgets,
    resolve_exact_point_group,
    resolve_frozen_core_template,
    resolve_run_uniqueness_comparator,
    resolve_surface_search_partition,
    setup_diversity_scorer,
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
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.initialization.steric_scoring import blmin_matrix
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
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    resolve_physical_mic,
    resolve_structure_mic,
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
from scgo.utils.timing_report import accumulate_timing
from scgo.utils.validation import (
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
_BH_UPHILL_EMA_DECAY: float = 0.80
_BH_UPHILL_TEMP_SCALE: float = 1.25
_BH_AUTO_TEMP_MAX: float = 5.0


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
    if rng is None:
        rng = np.random.default_rng()

    if movable_indices is None:
        movable_indices = list(range(len(atoms_new)))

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
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    db_enable_expression_indexes: bool = False,
    *,
    rng: np.random.Generator,
) -> list[tuple[float, Atoms]]:
    """Basin Hopping global optimization for a single trial.

    Returns a list of ``(energy, Atoms)`` local minima (deduplicated when
    ``deduplicate=True``, sorted by fitness for non-``low_energy`` strategies).
    """
    validate_atoms(atoms)
    calculator = validate_calculator_attached(atoms, "basin hopping")
    atoms = copy_atoms(atoms)
    atoms.calc = calculator
    validate_positive("fmax", fmax, strict=True)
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
    dr_is_auto = is_auto_sentinel(dr)
    if not dr_is_auto:
        validate_positive("dr", dr, strict=True)  # type: ignore[arg-type]
    temp_is_auto = is_auto_sentinel(temperature)
    if not temp_is_auto:
        validate_positive("temperature", temperature, strict=False)  # type: ignore[arg-type]
    validate_positive("move_fraction", move_fraction, strict=True)
    validate_in_range("move_fraction", move_fraction, 0.0, 1.0)
    validate_in_choices(
        "move_strategy", move_strategy, ["random", "highest_force", "lowest_force"]
    )

    run_ctx = validate_and_resolve_run_context(
        system_type=system_type,
        surface_config=surface_config,
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        fitness_strategy=fitness_strategy,
        diversity_update_interval=diversity_update_interval,
    )
    connectivity_factor = run_ctx.connectivity_factor
    policy = run_ctx.policy
    fitness_strategy = run_ctx.fitness_strategy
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
    n_slab_deposit = part_plan.n_slab_deposit
    movable_indices = list(range(part_plan.n_fixed, len(atoms)))
    if surface_mode and not movable_indices:
        raise SCGOValidationError(
            "Surface system has no movable atoms for basin hopping."
        )
    # Preserve full mobile span for uniqueness/diversity comparator before
    # freeze_core_geometry narrows movable_indices to adsorbate atoms (matches ga_go).
    n_top_uniqueness = len(movable_indices)
    mobile_composition = part_plan.search_composition
    deposit_composition = part_plan.deposit_composition
    maybe_apply_mobile_core_ads_tags(
        atoms,
        n_slab if surface_mode else 0,
        deposit_composition,
        adsorbate_definition,
        system_type,
    )
    validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=go_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        reference_core=reference_core,
        param_prefix="go",
    )
    if freeze_core_geometry:
        eff_slab_bh = n_slab if surface_mode else 0

        def _relax_bare_core_bh(core_syms: list[str]) -> tuple[float, Atoms]:
            n_c = len(core_syms)
            bare = atoms[: eff_slab_bh + n_c].copy()
            if surface_mode and surface_config is not None and eff_slab_bh > 0:
                attach_slab_constraints_from_surface_config(bare, surface_config)
            energy = perform_local_relaxation(
                bare,
                calculator,
                optimizer,
                fmax,
                niter_local_relaxation,
                center_after_relax=False,
                surface_mode=surface_mode,
                n_slab=eff_slab_bh,
                preserve_frame=True,
                assign_penalty_on_non_finite=False,
            )
            return energy, bare[eff_slab_bh : eff_slab_bh + n_c]

        core_template = resolve_frozen_core_template(
            reference_core=reference_core,
            adsorbate_definition=adsorbate_definition,
            surface_mode=surface_mode,
            slab_ref=surface_config.slab if surface_config is not None else None,
            relax_bare_core=_relax_bare_core_bh,
            skip_single_atom_relax=True,
        )
        n_core_bh = (
            len(adsorbate_definition.core_symbols)
            if adsorbate_definition is not None
            else 0
        )
        if core_template is not None:
            orig_pos_bh = atoms.get_positions()
            pos_bh = orig_pos_bh.copy()
            pos_bh[eff_slab_bh : eff_slab_bh + n_core_bh] = (
                core_template.get_positions()
            )
            core_mask_bh = np.zeros(len(atoms), dtype=bool)
            core_mask_bh[eff_slab_bh : eff_slab_bh + n_core_bh] = True
            frag_mask_bh = np.zeros(len(atoms), dtype=bool)
            frag_mask_bh[eff_slab_bh + n_core_bh :] = True
            drag_attached_adsorbate_fragments(
                orig_pos_bh,
                pos_bh,
                atoms.get_tags(),
                core_mask_bh,
                cell=atoms.cell,
                pbc=atoms.pbc,
                use_mic=bool(surface_mode) and bool(np.any(atoms.pbc)),
                fragment_mask=frag_mask_bh,
            )
            atoms.set_positions(pos_bh, apply_constraint=False)
        movable_indices = [i for i in movable_indices if i >= eff_slab_bh + n_core_bh]
        if not movable_indices:
            raise SCGOValidationError(
                "freeze_core_geometry=True left no movable adsorbate atoms in bh_go."
            )

    static_run_metadata = ga_run_metadata_extras(
        surface_config,
        n_slab,
        system_type,
        deposit_composition,
        adsorbate_definition=adsorbate_definition,
    )

    def _bh_row_metadata(
        structure: Atoms,
    ) -> dict[str, int | str | list[str] | list[int] | list[list[int]]]:
        constraints = extract_constraint_index_lists(structure)
        return {
            **static_run_metadata,
            "fix_atoms_indices_json": constraints["fix_atoms_indices"],
            "fix_bond_lengths_pairs_json": constraints["fix_bond_lengths_pairs"],
        }

    validation = StructureValidationPolicy.from_search_flags(
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
        n_slab_deposit=n_slab_deposit,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
    )
    n_core_sym = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )
    n_slab_sym = 0 if not surface_mode else n_slab
    normalized_pg = resolve_active_point_group(target_point_group)
    exact_pg = resolve_exact_point_group(system_type, target_point_group)

    def _attach_exact_pg(structure: Atoms) -> bool:
        if exact_pg is None:
            return True
        try:
            attach_point_group_constraint(
                structure,
                point_group=exact_pg,
                tol=symmetry_tol,
                n_slab=n_slab_sym,
                n_core=n_core_sym,
                adsorbate_definition=adsorbate_definition,
            )
        except SCGOValidationError:
            return False
        return True

    def _strip_exact_pg(structure: Atoms) -> None:
        if exact_pg is not None:
            strip_point_group_constraints(structure)

    n_frozen_prefix = int(movable_indices[0]) if movable_indices else 0
    all_atom_types = sorted({int(z) for z in atoms.get_atomic_numbers()})
    blmin = build_blmin_from_zs(all_atom_types, ratio=BLMIN_RATIO_DEFAULT)
    comp_mic = resolve_structure_mic(system_type, surface_config)
    physical_mic = resolve_physical_mic(system_type, surface_config)

    d_cov_bh = mean_covalent_bond_length(mobile_composition)
    dr_base = _BH_DR_INIT_BOND_FRAC * d_cov_bh if dr_is_auto else float(dr)
    dr_min_bound = _BH_DR_MIN_BOND_FRAC * d_cov_bh
    dr_max_bound = _BH_DR_MAX_BOND_FRAC * d_cov_bh
    temp_val = _BH_AUTO_TEMP_INIT if temp_is_auto else float(temperature)
    auto_temp_min = 1e-3 if fitness_strategy == FitnessStrategy.DIVERSITY else 0.02
    uphill_ema: float | None = None
    resolved_energy_tol = resolve_energy_tolerance(
        energy_tolerance,
        fmax=fmax,
        n_mobile=len(movable_indices),
    )

    # Scale adsorbate moves only; keep full dr/fraction for core when mixed.
    tags = atoms.get_tags()
    ads_movable = [i for i in movable_indices if int(tags[i]) > 0]
    core_movable = [i for i in movable_indices if int(tags[i]) == 0]
    mixed_core_ads = (
        policy.constrain_adsorbate_moves and bool(ads_movable) and bool(core_movable)
    )

    def _step_scales(
        cur_dr: float,
    ) -> tuple[float, float, float | None, float | None, list[int] | None]:
        if mixed_core_ads:
            return (
                cur_dr,
                move_fraction,
                cur_dr * policy.adsorbate_move_scale,
                min(move_fraction, _BH_MAX_ADSORBATE_MOVE_FRACTION),
                ads_movable,
            )
        if policy.constrain_adsorbate_moves and ads_movable:
            return (
                cur_dr * policy.adsorbate_move_scale,
                min(move_fraction, _BH_MAX_ADSORBATE_MOVE_FRACTION),
                None,
                None,
                None,
            )
        return (cur_dr, move_fraction, None, None, None)

    # Match GA/GO: mobile-only n_top and comparator_use_mic (not surface_mode alone).
    effective_n_top = (
        int(comparator_n_top) if comparator_n_top is not None else n_top_uniqueness
    )
    comparator, geometry, uniqueness_blocks = resolve_run_uniqueness_comparator(
        system_type=system_type,
        n_atoms=len(atoms),
        surface_config=surface_config,
        adsorbate_definition=adsorbate_definition,
        comparator_tol=comparator_tol,
        comparator_pair_cor_max=comparator_pair_cor_max,
        comparator_component_weights=comparator_component_weights,
        comparator_cross_weight=comparator_cross_weight,
        comparator_n_top=comparator_n_top,
        effective_n_top=effective_n_top,
        mic=comp_mic,
        symbols=mobile_composition,
    )

    # Load reference structures and create DiversityScorer for diversity strategy
    diversity_scorer = setup_diversity_scorer(
        fitness_strategy=fitness_strategy,
        diversity_reference_db=diversity_reference_db,
        composition=mobile_composition,
        n_to_optimize=effective_n_top,
        diversity_max_references=diversity_max_references,
        logger=logger,
        base_dir=output_dir,
        mic=comp_mic,
        uniqueness=geometry,
        blocks=uniqueness_blocks,
        system_type=system_type,
        verbosity=verbosity,
        db_composition=list(all_symbols),
        comparator=comparator,
    )

    db_file = (Path(output_dir).resolve() / "bh_go.db").resolve()
    db_preexisted = not clean and db_file.exists()
    # Detach calculator temporarily for DB setup to avoid pickling issues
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
        profile_t0 = perf_counter()
        profile_timings: dict[str, Any] = {}
        profile_counters: dict[str, int] = {
            "niter": int(niter),
            "accepted": 0,
            "rejected_invalid": 0,
        }
        per_iteration: list[dict[str, Any]] | None = [] if detailed_timing else None

        def _finish_bh_timing() -> None:
            extra: dict[str, Any] = {"counters": profile_counters}
            if per_iteration is not None:
                extra["per_iteration"] = per_iteration
            emit_search_timing(
                backend="basin_hopping",
                kind="bh",
                profile_t0=profile_t0,
                profile_timings=profile_timings,
                extra_payload=extra,
                output_dir=output_dir,
                timing_output_dir=timing_output_dir,
                write_timing_json=write_timing_json,
                timing_collector=timing_collector,
                log=logger,
                verbosity=verbosity,
                extra_timings={
                    "local_relaxation_s": float(
                        profile_timings.get("initial_local_relaxation_s", 0.0)
                    )
                    + float(profile_timings.get("offspring_local_relaxation_s", 0.0))
                },
            )

        a_current = bootstrap_unrelaxed_seed_candidate(
            da,
            atoms,
            db_preexisted=db_preexisted,
            run_id=run_id,
        )

        mob_slice_idx = np.arange(n_frozen_prefix, len(a_current), dtype=int)
        mov_set = set(movable_indices)
        bh_local_mov_mask = np.array(
            [int(g_idx) in mov_set for g_idx in mob_slice_idx], dtype=bool
        )
        bh_keep_ads_rigid = bool(
            freeze_adsorbate_internal_geometry or adsorbate_definition is not None
        )
        bh_surface_normal_axis = (
            int(surface_config.surface_normal_axis) if surface_config is not None else 2
        )
        bh_all_nums = a_current.get_atomic_numbers()
        bh_mob_nums = bh_all_nums[n_frozen_prefix:]
        bh_req_matrix = (
            blmin_matrix(bh_mob_nums, blmin) if len(bh_mob_nums) > 0 else None
        )
        bh_slab_req_full = (
            blmin_matrix(bh_mob_nums, blmin, bh_all_nums[:n_frozen_prefix])
            if n_frozen_prefix > 0 and len(bh_mob_nums) > 0
            else None
        )
        bh_req_cross_mov = (
            bh_slab_req_full[bh_local_mov_mask]
            if bh_slab_req_full is not None and bool(np.any(bh_local_mov_mask))
            else None
        )

        def _project_bh_geometry(candidate: Atoms) -> None:
            """Project clashing/disconnected BH candidate onto feasible steric manifold in-place."""
            if exact_pg is not None or not movable_indices or len(mob_slice_idx) == 0:
                return
            pos_all = candidate.get_positions()
            num_all = candidate.get_atomic_numbers()
            tag_all = candidate.get_tags()
            slab_prefix = candidate[:n_frozen_prefix] if n_frozen_prefix > 0 else None
            proj_mob = project_steric_and_connectivity(
                pos_all[n_frozen_prefix:],
                num_all[n_frozen_prefix:],
                blmin,
                cell=candidate.get_cell(),
                pbc=candidate.get_pbc(),
                tags=tag_all[n_frozen_prefix:],
                use_tags=bh_keep_ads_rigid,
                split_tag_zero=True,
                movable_mask=bh_local_mov_mask,
                slab=slab_prefix,
                test_dist_to_slab=n_frozen_prefix > 0,
                use_mic=physical_mic,
                check_connectivity=(
                    not policy.uses_surface and not freeze_core_geometry
                ),
                connectivity_factor=connectivity_factor,
                surface_normal_axis=bh_surface_normal_axis,
                max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
                margin=DEFAULT_LOCAL_RELIEF_MARGIN,
                rng=rng,
                req_matrix=bh_req_matrix,
                req_cross_mov=bh_req_cross_mov,
            )
            if (
                surface_mode
                and not policy.slab_is_search_target
                and slab_prefix is not None
            ):
                proj_mob = seat_positions_onto_slab(
                    proj_mob,
                    num_all[n_frozen_prefix:],
                    slab_prefix,
                    blmin,
                    connectivity_factor=connectivity_factor,
                    surface_normal_axis=bh_surface_normal_axis,
                    movable_mask=bh_local_mov_mask,
                    slab_req_matrix=bh_slab_req_full,
                )
            pos_all[n_frozen_prefix:] = proj_mob
            candidate.set_positions(pos_all, apply_constraint=False)

        def _prepare_and_relax_bh(structure: Atoms) -> float:
            try:
                return perform_local_relaxation(
                    structure,
                    calculator,
                    optimizer,
                    fmax,
                    niter_local_relaxation,
                    center_after_relax=not surface_mode and not freeze_core_geometry,
                    surface_mode=surface_mode,
                    n_slab=n_slab,
                    preserve_frame=freeze_core_geometry,
                    assign_penalty_on_non_finite=False,
                )
            finally:
                _strip_exact_pg(structure)

        def _prep_relax_frame(structure: Atoms) -> Atoms:
            return prepare_atoms_for_local_relax(
                structure,
                surface_mode=surface_mode,
                surface_config=surface_config,
                n_slab=(n_slab if surface_mode else 0),
                freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
                freeze_core_geometry=freeze_core_geometry,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_templates=adsorbate_fragment_template,
            )

        if fails_fast_geometric_prefilter(
            a_current, blmin, n_slab=n_frozen_prefix, use_mic=physical_mic
        ):
            _project_bh_geometry(a_current)

        a_current = _prep_relax_frame(a_current)
        if not _attach_exact_pg(a_current):
            kill_candidate_if_present(da, a_current)
            logger.warning(
                "bh_go rejecting run: cannot attach point-group projection to "
                "the initial seed."
            )
            _finish_bh_timing()
            return collect_run_minima(da, run_id=run_id, ga_eligible_default=True)
        t_rel0 = perf_counter()
        e_current = _prepare_and_relax_bh(a_current)
        profile_timings["initial_local_relaxation_s"] = perf_counter() - t_rel0
        if is_failed_relaxation(e_current, a_current):
            kill_candidate_if_present(da, a_current)
            logger.warning(
                "bh_go aborting run: initial seed relaxation produced failed/"
                "non-finite output (energy=%r).",
                e_current,
            )
            _finish_bh_timing()
            return collect_run_minima(da, run_id=run_id, ga_eligible_default=True)
        current_forces = _extract_cached_forces(a_current)
        initial_seed_eligible = True
        try:
            validate_minimum_structure(
                a_current,
                system_type=system_type,
                surface_config=surface_config,
                n_slab=n_slab if surface_mode else None,
                adsorbate_definition=adsorbate_definition,
                validation=validation,
                rewrite_point_group=False,
            )
        except SCGOValidationError as exc:
            # Keep as walk start; exclude from returned minima via ga_eligible.
            initial_seed_eligible = False
            logger.warning(
                "Initial relaxed seed fails structural gate (%s); proceeding "
                "with it as the starting structure but excluding it from "
                "returned minima.",
                exc,
            )
        set_tags(
            a_current,
            ga_eligible=initial_seed_eligible,
            **_bh_row_metadata(a_current),
        )

        if run_id is not None:
            set_tags(a_current, run_id=run_id)

        fitness_current = calculate_fitness(
            energy=e_current,
            atoms=a_current,
            strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
        )
        set_fitness_in_atoms(a_current, fitness_current, fitness_strategy)

        t_db0 = perf_counter()
        database_retry(
            lambda: da.add_relaxed_step(a_current),
            config=PRESET_HPC,
        )
        profile_timings["initial_relaxed_write_s"] = perf_counter() - t_db0

        log_info_v(
            logger,
            "Starting Basin Hopping with fitness_strategy='%s' "
            "(initial energy: %.4f eV, fitness: %.4f)",
            fitness_strategy,
            e_current,
            fitness_current,
            verbosity=verbosity,
        )

        iteration_iterator = tqdm(
            range(niter),
            desc=f"  BH iterations for {len(atoms)} atoms",
            disable=not should_show_progress(verbosity),
        )

        def _structure_error(
            trial: Atoms, *, rewrite_point_group: bool
        ) -> SCGOValidationError | None:
            try:
                validate_minimum_structure(
                    trial,
                    system_type=system_type,
                    surface_config=surface_config,
                    n_slab=n_slab if surface_mode else None,
                    adsorbate_definition=adsorbate_definition,
                    validation=validation,
                    rewrite_point_group=rewrite_point_group,
                )
            except SCGOValidationError as exc:
                return exc
            return None

        def _preserve_trial(trial: Atoms) -> Atoms | None:
            return preserve_mutant_symmetry(
                trial,
                system_type=system_type,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                n_slab=n_slab_sym,
                n_core=n_core_sym,
                adsorbate_definition=adsorbate_definition,
            )

        def _standard_move(
            current: Atoms,
            move_dr: float,
            move_frac: float,
            ads_dr: float | None,
            ads_frac: float | None,
            ads_indices_arg: list[int] | None,
        ) -> tuple[Atoms, str]:
            nonlocal current_forces
            if current_forces is None and move_strategy in (
                "highest_force",
                "lowest_force",
            ):
                current_forces = np.asarray(current.get_forces(), dtype=float)
            return _move_atoms(
                current,
                move_dr,
                move_frac,
                move_strategy=move_strategy,
                rng=rng,
                movable_indices=movable_indices,
                move_by_tag_groups=freeze_adsorbate_internal_geometry,
                recenter_com=not surface_mode and not freeze_core_geometry,
                adsorbate_movable_indices=ads_indices_arg,
                adsorbate_dr=ads_dr,
                adsorbate_move_fraction=ads_frac,
                forces=current_forces,
            )

        def _symmetry_move(
            current: Atoms,
            move_dr: float,
            move_frac: float,
        ) -> tuple[Atoms, str] | None:
            moved = displace_core_representatives_along_free_axes(
                current,
                rng,
                strength=move_dr,
                move_frac=move_frac,
                n_slab=n_slab_sym,
                n_core=n_core_sym,
                adsorbate_definition=adsorbate_definition,
                tol=symmetry_tol,
                point_group=normalized_pg,
            )
            if moved is None:
                return None
            preserved = _preserve_trial(moved)
            if preserved is None:
                return None
            return preserved, "Moved_atoms: symmetry_representatives"

        def _shrink_dr() -> None:
            nonlocal dr_base
            if dr_is_auto:
                dr_base = float(
                    np.clip(
                        dr_base * _BH_DR_SHRINK_FACTOR,
                        dr_min_bound,
                        dr_max_bound,
                    )
                )

        def _maybe_update_diversity_references(iteration: int) -> None:
            nonlocal fitness_current
            # Periodic reference update for diversity strategy: run on the
            # iteration cadence using a_current (outside ``if accept:`` and even
            # when the trial was rejected early so intervals are never skipped;
            # 1-indexed so iteration 0 does not fire immediately).
            if (
                fitness_strategy == FitnessStrategy.DIVERSITY
                and diversity_scorer is not None
                and (iteration + 1) % diversity_update_interval == 0
            ):
                diversity_scorer.add_reference(a_current)
                fitness_current = calculate_fitness(
                    energy=e_current,
                    atoms=a_current,
                    strategy=fitness_strategy,
                    diversity_scorer=diversity_scorer,
                )
                log_debug_v(
                    logger,
                    "Updated reference structures (total: %d)",
                    len(diversity_scorer),
                    verbosity=verbosity,
                )

        def _reject_trial(
            cand: Atoms | None = None,
            msg: str | None = None,
            *msg_args: Any,
            warn: bool = False,
        ) -> None:
            profile_counters["rejected_invalid"] += 1
            _shrink_dr()
            if cand is not None:
                kill_candidate_if_present(da, cand)
            if msg is not None:
                if warn:
                    logger.warning(msg, *msg_args)
                else:
                    log_debug_v(logger, msg, *msg_args, verbosity=verbosity)

        def _run_bh_iteration(iteration: int) -> None:
            nonlocal a_current, e_current, fitness_current, current_forces
            nonlocal dr_base, temp_val, uphill_ema
            move_dr, move_frac, ads_dr, ads_frac, ads_indices_arg = _step_scales(
                dr_base
            )
            use_rep_moves = bh_uses_representative_moves(
                system_type=system_type,
                target_point_group=target_point_group,
                atoms=a_current,
            )
            if use_rep_moves:
                moved = _symmetry_move(a_current, move_dr, move_frac)
                if moved is None:
                    return _reject_trial()
                cand_trial, desc = moved
            else:
                cand_trial, desc = _standard_move(
                    a_current, move_dr, move_frac, ads_dr, ads_frac, ads_indices_arg
                )
                _project_bh_geometry(cand_trial)
                preserved_trial = _preserve_trial(cand_trial)
                if preserved_trial is None:
                    return _reject_trial()
                cand_trial = preserved_trial
            strip_parent_db_tags(cand_trial)
            a_trial = _prep_relax_frame(cand_trial)
            if run_id is not None:
                set_tags(a_trial, run_id=run_id)
            if fails_fast_geometric_prefilter(
                a_trial, blmin, n_slab=n_frozen_prefix, use_mic=physical_mic
            ):
                return _reject_trial()
            invalid_pre = _structure_error(a_trial, rewrite_point_group=True)
            if invalid_pre is not None:
                return _reject_trial(
                    None,
                    "Iteration %d: rejecting pre-relax trial structure (%s)",
                    iteration,
                    invalid_pre,
                )
            if not _attach_exact_pg(a_trial):
                return _reject_trial(
                    None,
                    "Iteration %d: rejecting trial (cannot attach point-group projection)",
                    iteration,
                )

            # PointGroupProjection cannot serialize to ASE DB; hold it across insert.
            saved_pg_constraints = (
                list(a_trial.constraints) if exact_pg is not None else None
            )
            if exact_pg is not None:
                _strip_exact_pg(a_trial)

            t_ins0 = perf_counter()
            database_retry(
                lambda: da.add_unrelaxed_candidate(a_trial, description=desc),
                config=PRESET_HPC,
            )
            dt_ins = perf_counter() - t_ins0
            accumulate_timing(profile_timings, "offspring_unrelaxed_insert_s", dt_ins)
            if saved_pg_constraints is not None:
                a_trial.set_constraint(saved_pg_constraints)

            t_rel0 = perf_counter()
            e_trial = _prepare_and_relax_bh(a_trial)
            dt_rel = perf_counter() - t_rel0
            accumulate_timing(profile_timings, "offspring_local_relaxation_s", dt_rel)
            if is_failed_relaxation(e_trial, a_trial):
                return _reject_trial(
                    a_trial,
                    "Iteration %d: rejecting trial with failed/non-finite relaxation output (energy=%r)",
                    iteration,
                    e_trial,
                    warn=True,
                )
            invalid = _structure_error(a_trial, rewrite_point_group=False)
            if invalid is not None:
                return _reject_trial(
                    a_trial,
                    "Iteration %d: rejecting invalid trial structure (%s)",
                    iteration,
                    invalid,
                )
            # Don't inherit ga_eligible=False from an invalid initial seed.
            set_tags(
                a_trial,
                ga_eligible=True,
                **_bh_row_metadata(a_trial),
            )
            if run_id is not None:
                set_tags(a_trial, run_id=run_id)

            fitness_trial = calculate_fitness(
                energy=e_trial,
                atoms=a_trial,
                strategy=fitness_strategy,
                diversity_scorer=diversity_scorer,
            )
            set_fitness_in_atoms(a_trial, fitness_trial, fitness_strategy)

            def _add_trial_relaxed(_t: Atoms = a_trial) -> Any:
                return da.add_relaxed_step(_t)

            t_w0 = perf_counter()
            database_retry(
                _add_trial_relaxed,
                config=PRESET_HPC,
            )
            dt_w = perf_counter() - t_w0
            accumulate_timing(profile_timings, "offspring_relaxed_write_s", dt_w)

            # Robbins-Monro online adaptation for auto dr (target ~55% basin escape)
            if dr_is_auto:
                same_basin = abs(
                    e_trial - e_current
                ) <= resolved_energy_tol and comparator.looks_like(a_trial, a_current)
                rm_lr = _BH_RM_LR_SCALE / ((iteration + _BH_RM_LR_OFFSET) ** 0.5)
                # same_basin=1 -> increase dr; same_basin=0 -> decrease dr toward 45% same-basin
                dr_base = float(
                    np.clip(
                        dr_base
                        * np.exp(
                            rm_lr
                            * ((1.0 if same_basin else 0.0) - _BH_TARGET_SAME_BASIN)
                        ),
                        dr_min_bound,
                        dr_max_bound,
                    )
                )

            # Fitness-based acceptance criterion
            accept = False
            if fitness_trial > fitness_current:
                # Better fitness - always accept
                accept = True
                log_debug_v(
                    logger,
                    "Iteration %d: Accepting (fitness improved: %.4f → %.4f)",
                    iteration,
                    fitness_current,
                    fitness_trial,
                    verbosity=verbosity,
                )
            else:
                fitness_diff = fitness_trial - fitness_current
                if temp_is_auto and fitness_diff < -1e-6:
                    uphill_mag = abs(float(fitness_diff))
                    uphill_ema = (
                        uphill_mag
                        if uphill_ema is None
                        else _BH_UPHILL_EMA_DECAY * uphill_ema
                        + (1.0 - _BH_UPHILL_EMA_DECAY) * uphill_mag
                    )
                    # Target ~45% uphill Metropolis acceptance: T = |dE| / (-ln 0.45)
                    temp_val = float(
                        np.clip(
                            _BH_UPHILL_TEMP_SCALE * uphill_ema,
                            auto_temp_min,
                            _BH_AUTO_TEMP_MAX,
                        )
                    )
                if temp_val > 0.0:
                    acceptance_prob = float(
                        np.exp(np.clip(fitness_diff / temp_val, -100.0, 0.0))
                    )
                    accept = bool(rng.random() < acceptance_prob)

                    log_debug_v(
                        logger,
                        "Iteration %d: Metropolis test "
                        "(fitness_diff: %.4f, acceptance_prob: %.4f, accept: %s)",
                        iteration,
                        fitness_diff,
                        acceptance_prob,
                        accept,
                        verbosity=verbosity,
                    )

            if accept:
                profile_counters["accepted"] += 1
                current_forces = _extract_cached_forces(a_trial)
                a_current = copy_atoms(a_trial)
                # copy_atoms() drops ``calc``; re-attach so force-based moves and
                # the next relaxation keep working (MACE/UMA fail without it).
                a_current.calc = calculator
                e_current = e_trial
                fitness_current = fitness_trial

            if per_iteration is not None:
                per_iteration.append(
                    {
                        "iteration": int(iteration),
                        "timings_s": {
                            "unrelaxed_insert_s": dt_ins,
                            "local_relaxation_s": dt_rel,
                            "relaxed_write_s": dt_w,
                        },
                    }
                )

        for iteration in iteration_iterator:
            _run_bh_iteration(iteration)
            _maybe_update_diversity_references(iteration)

        # Drop ga_eligible=False seeds; untagged older rows stay eligible.
        all_minima = collect_run_minima(
            da,
            run_id=run_id,
            ga_eligible_default=True,
        )

        if not all_minima:
            _finish_bh_timing()
            return []

        result_minima = (
            filter_unique_minima(
                all_minima, resolved_energy_tol, comparer=comparator, fmax=fmax
            )
            if deduplicate
            else all_minima
        )

        sort_minima_by_fitness(
            result_minima,
            fitness_strategy,
            logger,
            verbosity=verbosity,
            diversity_scorer=diversity_scorer,
        )

        _finish_bh_timing()
        return result_minima
