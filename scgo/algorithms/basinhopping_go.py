"""Basin Hopping global optimization implementation for atomic clusters.

This module implements the Basin Hopping algorithm, a global optimization method
that explores the potential energy surface through iterative random moves and
local minimizations, with Metropolis acceptance criteria.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS
from ase.optimize.optimize import Optimizer
from tqdm import tqdm

from scgo.algorithms.ga_common import (
    _extract_cached_forces,
    _restore_frozen_core_frame,
    bootstrap_unrelaxed_seed_candidate,
    collect_run_minima,
    ga_run_metadata_extras,
    maybe_apply_mobile_core_ads_tags,
    resolve_run_uniqueness_comparator,
    setup_diversity_scorer,
    sort_minima_by_fitness,
    validate_and_resolve_run_context,
)
from scgo.ase_ga_patches.mutations._common import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_SOFT_RELIEF_MAX_STEPS,
    _closest_atom_pair,
    _expand_atomic_tag_zero,
    project_steric_and_connectivity,
    strip_parent_db_tags,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.constraints import prepare_atoms_for_local_relax
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    is_auto_sentinel,
    is_penalty_energy,
)
from scgo.database import close_data_connection, setup_database
from scgo.database.sync import PRESET_HPC, database_retry
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.constraints import attach_slab_constraints_from_surface_config
from scgo.surface.partition import resolve_slab_search_partition
from scgo.symmetry.constraints import (
    attach_point_group_constraint,
    strip_point_group_constraints,
)
from scgo.symmetry.operators import (
    bh_uses_representative_moves,
    preserve_mutant_symmetry,
)
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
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
    get_system_policy,
    resolve_physical_mic,
    resolve_structure_mic,
    validate_cluster_adsorbate_targeting,
    validate_minimum_structure,
)
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    set_fitness_in_atoms,
)
from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter
from scgo.utils.helpers import (
    calculator_detached,
    copy_atoms,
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
from scgo.utils.timing_report import (
    accumulate_timing,
    build_timing_payload,
    cpu_non_relax_seconds_from_timings,
    emit_timing_data,
    log_timing_summary,
)
from scgo.utils.validation import (
    validate_atoms,
    validate_calculator_attached,
    validate_in_choices,
    validate_in_range,
    validate_integer,
    validate_positive,
)

logger = get_logger(__name__)

_BH_MAX_ADSORBATE_MOVE_FRACTION: float = 0.25


def _move_atoms(
    atoms: Atoms,
    dr: float,
    move_fraction: float = 0.3,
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
    """Apply a random displacement to a subset of atoms.

    Args:
        atoms: The ASE Atoms object to apply displacement to.
        dr: The maximum displacement distance for each atom during the random
            move step (in Angstrom). Used for core / non-adsorbate atoms.
        move_fraction: The fraction of atoms to move during each perturbation step.
            Used for core / non-adsorbate atoms.
        move_strategy: The strategy for selecting atoms to move ('random',
            'highest_force', 'lowest_force').
        rng: Optional numpy random number generator for reproducibility.
        movable_indices: Indices that may be displaced.
        move_by_tag_groups: Move whole tag groups together when True.
        recenter_com: If True (default), restore the pre-move center of mass
            after the displacement. Set False for surface systems so the slab
            registry is preserved.
        adsorbate_movable_indices: Subset of movable indices treated as adsorbate
            (receive ``adsorbate_dr`` / ``adsorbate_move_fraction`` when set).
        adsorbate_dr: Displacement scale for adsorbate atoms/groups. When None,
            all movable atoms use ``dr``.
        adsorbate_move_fraction: Move fraction for adsorbate atoms/groups. When
            None, all movable atoms use ``move_fraction``.

    Returns:
        A tuple (Atoms, description) where description lists moved atoms
        in 1-indexed form.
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

    def _select_atom_indices(
        pool: list[int],
        fraction: float,
    ) -> list[int]:
        n_atoms = len(pool)
        if n_atoms == 0:
            return []
        min_to_move = 1 if n_atoms == 1 else 2
        n_to_move_calculated = int(n_atoms * fraction)
        n_to_move = min(n_atoms, max(min_to_move, n_to_move_calculated))
        if move_strategy == "random":
            return list(rng.choice(pool, size=n_to_move, replace=False))
        if move_strategy in ("highest_force", "lowest_force"):
            f_arr = _get_forces()
            force_magnitudes = np.linalg.norm(f_arr[pool], axis=1)
            sorted_local = np.argsort(force_magnitudes)
            sorted_indices = np.asarray(pool, dtype=int)[sorted_local]
            if move_strategy == "highest_force":
                return list(sorted_indices[-n_to_move:])
            return list(sorted_indices[:n_to_move])
        raise SCGOValidationError(f"Unknown move_strategy: {move_strategy}")

    positions = atoms_new.get_positions()
    cm = atoms_new.get_center_of_mass()
    disp = np.zeros_like(positions)
    indices_to_move: list[int] = []

    groups: dict[int, list[int]] = {}

    def _choose_groups(pool: list[int], fraction: float) -> list[int]:
        n_groups = len(pool)
        if n_groups == 0:
            return []
        n_to_move_groups = min(n_groups, max(1, int(n_groups * fraction)))
        if move_strategy == "random":
            return list(rng.choice(pool, size=n_to_move_groups, replace=False))
        if move_strategy in ("highest_force", "lowest_force"):
            f_arr = _get_forces()
            group_mags = np.array(
                [
                    float(np.mean(np.linalg.norm(f_arr[groups[g]], axis=1)))
                    for g in pool
                ],
                dtype=float,
            )
            sorted_local = np.argsort(group_mags)
            sorted_groups = [pool[int(i)] for i in sorted_local]
            if move_strategy == "highest_force":
                return sorted_groups[-n_to_move_groups:]
            return sorted_groups[:n_to_move_groups]
        raise SCGOValidationError(f"Unknown move_strategy: {move_strategy}")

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

        def _is_ads_group(group_id: int) -> bool:
            return use_split and any(int(i) in ads_set for i in groups[group_id])

        core_group_ids = [g for g in group_ids if not _is_ads_group(g)]
        ads_group_ids = [g for g in group_ids if _is_ads_group(g)]

        if use_split and (core_group_ids or ads_group_ids):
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

    for candidates, fraction, scale, is_group in pools:
        if is_group:
            for group_id in _choose_groups(candidates, fraction):
                group_indices = groups[group_id]
                disp[group_indices, :] = scale * rng.uniform(-1.0, 1.0, 3)
                indices_to_move.extend(group_indices)
        else:
            chosen = _select_atom_indices(candidates, fraction)
            if chosen:
                disp[chosen, :] = rng.uniform(-1.0, 1.0, (len(chosen), 3)) * scale
                indices_to_move.extend(chosen)

    if not indices_to_move:
        return atoms_new, "Moved_atoms: none"

    atoms_new.set_positions(positions + disp)
    if recenter_com:
        atoms_new.translate(cm - atoms_new.get_center_of_mass())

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
    move_fraction: float = 0.3,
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

    Args:
        atoms: Initial Atoms object representing the cluster. Calculator must be attached.
        output_dir: Directory where ASE database for the run will be stored.
        niter: Total number of Basin Hopping iterations.
        fmax: Maximum force criterion for convergence in local relaxations (eV/Å).
        niter_local_relaxation: Maximum steps allowed for each local relaxation.
        optimizer: ASE optimizer class (e.g., BFGS) for local relaxations.
        rng: Random number generator (numpy.random.Generator). Required.
        dr: Maximum displacement distance for each atom during random move step (Å),
            or ``"auto"`` (default) for covalent-bond-scaled Robbins-Monro adaptation.
        move_fraction: Fraction of atoms to move during each perturbation step.
        move_strategy: Strategy for selecting atoms to move ('random', 'highest_force', 'lowest_force').
        temperature: Metropolis energy scale (eV) for accepting uphill fitness
            moves, or ``"auto"`` (default) for adaptive uphill EMA scaling.
        write_timing_json: Optional ``timing.json`` (see ``timing_output_dir``).
            Set in ``optimizer_params['bh']`` inside ``params``/``go_params``.
        detailed_timing: Per-iteration split rows in JSON when ``write_timing_json``
            is set.
        timing_output_dir: Directory for ``timing.json`` (defaults to ``output_dir``
            when ``run_trials`` is not used).
        timing_collector: Optional list appended with the timing payload after the
            run (always, independent of ``write_timing_json``).
        deduplicate: If True (default), filter to structurally unique minima.
        energy_tolerance: Energy difference (eV) below which structures are considered duplicates.
        comparator_tol: Tolerance for interatomic distance comparator.
        comparator_pair_cor_max: Maximum pair correlation for comparator.
        comparator_n_top: Optional override of trailing mobile-atom count.
        verbosity: Verbosity level (0=quiet, 1=normal, 2=debug, 3=trace). Default 1.
        run_id: Optional run ID for tracking.
        clean: If True, remove an existing database in the output directory.
        fitness_strategy: Fitness strategy. One of: "low_energy", "high_energy", "diversity".
            Default "low_energy".
        diversity_reference_db: Glob pattern for reference structure databases.
            Required when fitness_strategy="diversity".
        diversity_max_references: Maximum number of reference structures to load.
        diversity_update_interval: Iterations between reference updates.

    Returns:
        List of (energy, Atoms) tuples for local minima found. If deduplicate=True (default),
        filtered to structurally unique minima, sorted by fitness (highest first) for
        non-low_energy strategies, or by energy (lowest first) for low_energy.

    Raises:
        SCGOValidationError: If atoms is not an ASE Atoms object, niter is not a
            positive integer, no calculator is attached, or any other parameter
            is invalid.
    """
    validate_atoms(atoms)
    calculator = validate_calculator_attached(atoms, "basin hopping")
    atoms = copy_atoms(atoms)
    atoms.calc = calculator
    validate_positive("fmax", fmax, strict=True)
    if is_auto_sentinel(niter, include_none=False) or is_auto_sentinel(
        niter_local_relaxation, include_none=False
    ):
        from scgo.system_types.composition import resolve_search_mobile_composition
        from scgo.utils.search_budget import auto_niter_local_relaxation, bh_auto_budget

        policy_auto = get_system_policy(system_type)
        eff_n_slab_auto = (
            n_slab
            if n_slab > 0
            else (len(surface_config.slab) if surface_config is not None else 0)
        )
        if policy_auto.slab_is_search_target and not policy_auto.has_adsorbate:
            raw_deposit_comp: list[str] = []
        elif policy_auto.uses_surface:
            raw_deposit_comp = list(atoms.get_chemical_symbols()[eff_n_slab_auto:])
        else:
            raw_deposit_comp = list(atoms.get_chemical_symbols())
        auto_comp = (
            resolve_search_mobile_composition(
                system_type=system_type,
                composition=raw_deposit_comp,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
            if (surface_config is not None or not policy_auto.slab_is_search_target)
            else (raw_deposit_comp or list(atoms.get_chemical_symbols()))
        )
        if is_auto_sentinel(niter, include_none=False):
            niter = bh_auto_budget(
                raw_deposit_comp,
                system_type=system_type,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
        if is_auto_sentinel(niter_local_relaxation, include_none=False):
            niter_local_relaxation = auto_niter_local_relaxation(
                auto_comp,
                system_type=system_type,
                fmax=float(fmax),
                adsorbate_definition=adsorbate_definition,
            )
    validate_integer("niter", niter)
    niter = int(niter)
    validate_positive("niter", niter, strict=True)
    validate_integer("niter_local_relaxation", niter_local_relaxation)
    niter_local_relaxation = int(niter_local_relaxation)
    validate_positive("niter_local_relaxation", niter_local_relaxation, strict=True)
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
    )
    connectivity_factor = run_ctx.connectivity_factor
    policy = run_ctx.policy
    fitness_strategy = run_ctx.fitness_strategy
    if fitness_strategy == FitnessStrategy.DIVERSITY:
        validate_integer("diversity_update_interval", diversity_update_interval)
        validate_positive(
            "diversity_update_interval", diversity_update_interval, strict=True
        )
    surface_mode = policy.uses_surface

    movable_indices = list(range(len(atoms)))
    # Match GA storage / run_trials backstop: for slab-search types the frozen
    # bottom prefix is the deposit boundary in structural gates.
    n_slab_deposit: int | None = None
    if surface_mode:
        if policy.slab_is_search_target:
            if surface_config is None:
                raise SCGOValidationError(
                    f"system_type={system_type!r} requires surface_config."
                )
            n_slab = len(surface_config.slab)
            part = resolve_slab_search_partition(surface_config)
            movable_indices = list(range(part.n_fixed, len(atoms)))
            n_slab_deposit = int(part.n_fixed)
        else:
            if n_slab <= 0:
                if surface_config is None:
                    raise SCGOValidationError(
                        "Surface system type requires n_slab > 0 or surface_config."
                    )
                n_slab = len(surface_config.slab)
            movable_indices = list(range(n_slab, len(atoms)))
        if not movable_indices:
            raise SCGOValidationError(
                "Surface system has no movable atoms for basin hopping."
            )

    all_symbols = list(atoms.get_chemical_symbols())
    mobile_composition = [all_symbols[i] for i in movable_indices]
    deposit_composition = (
        all_symbols[n_slab:] if surface_mode and n_slab > 0 else list(all_symbols)
    )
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
        from scgo.cluster_adsorbate.constraints import resolve_reference_core_atoms

        if adsorbate_definition is None or not adsorbate_definition.core_symbols:
            raise SCGOValidationError(
                "freeze_core_geometry=True requires an adsorbate_definition with core_symbols."
            )
        n_core_bh = len(adsorbate_definition.core_symbols)
        eff_slab_bh = n_slab if surface_mode else 0
        if reference_core is not None:
            core_bh = resolve_reference_core_atoms(
                reference_core,
                core_symbols=adsorbate_definition.core_symbols,
                slab_ref=(
                    surface_config.slab
                    if (surface_mode and surface_config is not None)
                    else None
                ),
            )
            _restore_frozen_core_frame(
                atoms,
                n_slab=eff_slab_bh,
                reference_core_positions=core_bh.get_positions(),
                surface_mode=surface_mode,
            )
        elif n_core_bh >= 2:
            bare_core_bh = atoms[: eff_slab_bh + n_core_bh].copy()
            if surface_mode and surface_config is not None and eff_slab_bh > 0:
                attach_slab_constraints_from_surface_config(
                    bare_core_bh, surface_config
                )
            orig_core_pos = bare_core_bh.get_positions()[
                eff_slab_bh : eff_slab_bh + n_core_bh
            ].copy()
            e_bare_core = perform_local_relaxation(
                bare_core_bh,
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
            relaxed_core_pos = bare_core_bh.get_positions()[
                eff_slab_bh : eff_slab_bh + n_core_bh
            ]
            if is_penalty_energy(float(e_bare_core)) or not bool(
                np.all(np.isfinite(relaxed_core_pos))
            ):
                raise SCGORuntimeError(
                    "freeze_core_geometry=True failed to relax bare core template "
                    f"(energy={e_bare_core!r})."
                )
            pos_bh = atoms.get_positions().copy()
            use_mic_shift = bool(surface_mode) and bool(np.any(atoms.pbc))
            pos_bh[eff_slab_bh : eff_slab_bh + n_core_bh] = relaxed_core_pos
            tags_bh = atoms.get_tags()
            for t_val in sorted(
                {int(t) for t in tags_bh[eff_slab_bh + n_core_bh :] if int(t) > 0}
            ):
                frag_idx = [
                    idx
                    for idx in range(eff_slab_bh + n_core_bh, len(atoms))
                    if int(tags_bh[idx]) == t_val
                ]
                if not frag_idx:
                    continue
                _, near_k = _closest_atom_pair(
                    pos_bh[frag_idx],
                    orig_core_pos,
                    cell=atoms.cell,
                    pbc=atoms.pbc,
                    use_mic=use_mic_shift,
                )
                pos_bh[frag_idx] += relaxed_core_pos[near_k] - orig_core_pos[near_k]
            atoms.set_positions(pos_bh)
        movable_indices = [i for i in movable_indices if i >= eff_slab_bh + n_core_bh]
        if not movable_indices:
            raise SCGOValidationError(
                "freeze_core_geometry=True left no movable adsorbate atoms in bh_go."
            )

    def _run_metadata_extras() -> dict[
        str, int | str | list[str] | list[int] | list[list[int]]
    ]:
        return ga_run_metadata_extras(
            surface_config,
            n_slab,
            system_type,
            deposit_composition,
            adsorbate_definition=adsorbate_definition,
        )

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
    normalized_pg = normalize_point_group(target_point_group)
    exact_pg = normalized_pg if enforce_exact_symmetry(system_type) else None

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
    dr_base = 0.25 * d_cov_bh if dr_is_auto else float(dr)
    dr_min_bound, dr_max_bound = 0.08 * d_cov_bh, 0.65 * d_cov_bh
    temp_val = 0.25 if temp_is_auto else float(temperature)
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
        int(comparator_n_top) if comparator_n_top is not None else len(movable_indices)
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

    db_file = str((Path(output_dir).resolve() / "bh_go.db").resolve())
    db_preexisted = not clean and os.path.exists(db_file)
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

    exc_occurred = False
    try:
        profile_t0 = perf_counter()
        profile_timings: dict[str, Any] = {}
        profile_counters: dict[str, int] = {
            "niter": int(niter),
            "accepted": 0,
            "rejected_invalid": 0,
        }
        per_iteration: list[dict[str, Any]] | None = [] if detailed_timing else None

        def _finish_bh_timing() -> None:
            total = perf_counter() - profile_t0
            profile_timings["total_wall_s"] = total
            profile_timings["kind"] = "bh"
            profile_timings["local_relaxation_s"] = float(
                profile_timings.get("initial_local_relaxation_s", 0.0)
            ) + float(profile_timings.get("offspring_local_relaxation_s", 0.0))
            profile_timings["cpu_non_relax_s"] = cpu_non_relax_seconds_from_timings(
                profile_timings
            )
            log_timing_summary(
                logger, "basin_hopping", profile_timings, verbosity=verbosity
            )
            timing_dir = (
                timing_output_dir if timing_output_dir is not None else output_dir
            )
            run_id_for_timing = os.path.basename(str(timing_dir).rstrip(os.sep))
            extra: dict[str, Any] = {"counters": profile_counters}
            if per_iteration is not None:
                extra["per_iteration"] = per_iteration
            out = build_timing_payload(
                backend="basin_hopping",
                timings_s=profile_timings,
                run_id=run_id_for_timing,
                extra=extra,
            )
            emit_timing_data(
                out,
                write_timing_json=write_timing_json,
                output_dir=output_dir,
                timing_output_dir=timing_output_dir,
                timing_collector=timing_collector,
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
                max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
                margin=DEFAULT_LOCAL_RELIEF_MARGIN,
                rng=rng,
            )
            pos_all[n_frozen_prefix:] = proj_mob
            candidate.set_positions(pos_all, apply_constraint=False)

        if fails_fast_geometric_prefilter(
            a_current, blmin, n_slab=n_frozen_prefix, use_mic=physical_mic
        ):
            _project_bh_geometry(a_current)

        a_current = prepare_atoms_for_local_relax(
            a_current,
            surface_mode=surface_mode,
            surface_config=surface_config,
            n_slab=(n_slab if surface_mode else 0),
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_templates=adsorbate_fragment_template,
        )
        if not _attach_exact_pg(a_current):
            seed_confid_rejected = a_current.info.get("confid")
            if seed_confid_rejected is not None:
                seed_cid = int(seed_confid_rejected)
                database_retry(
                    lambda: da.kill_candidate(seed_cid),
                    config=PRESET_HPC,
                )
            logger.warning(
                "bh_go rejecting run: cannot attach point-group projection to "
                "the initial seed."
            )
            _finish_bh_timing()
            return collect_run_minima(da, run_id=run_id, ga_eligible_default=True)
        t_rel0 = perf_counter()
        try:
            e_current = perform_local_relaxation(
                a_current,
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
            _strip_exact_pg(a_current)
        profile_timings["initial_local_relaxation_s"] = perf_counter() - t_rel0
        if is_penalty_energy(float(e_current)) or not bool(
            np.all(np.isfinite(a_current.get_positions()))
        ):
            seed_confid_failed = a_current.info.get("confid")
            if seed_confid_failed is not None:
                seed_cid_failed = int(seed_confid_failed)
                database_retry(
                    lambda: da.kill_candidate(seed_cid_failed),
                    config=PRESET_HPC,
                )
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
            **_run_metadata_extras(),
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
                        dr_base * 0.90,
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
                    profile_counters["rejected_invalid"] += 1
                    _shrink_dr()
                    return
                cand_trial, desc = moved
            else:
                cand_trial, desc = _standard_move(
                    a_current, move_dr, move_frac, ads_dr, ads_frac, ads_indices_arg
                )
                _project_bh_geometry(cand_trial)
                preserved_trial = _preserve_trial(cand_trial)
                if preserved_trial is None:
                    profile_counters["rejected_invalid"] += 1
                    _shrink_dr()
                    return
                cand_trial = preserved_trial
            strip_parent_db_tags(cand_trial)
            a_trial = prepare_atoms_for_local_relax(
                cand_trial,
                surface_mode=surface_mode,
                surface_config=surface_config,
                n_slab=(n_slab if surface_mode else 0),
                freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
                freeze_core_geometry=freeze_core_geometry,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_templates=adsorbate_fragment_template,
            )
            if run_id is not None:
                set_tags(a_trial, run_id=run_id)
            if fails_fast_geometric_prefilter(
                a_trial,
                blmin,
                n_slab=n_frozen_prefix,
                use_mic=physical_mic,
            ):
                profile_counters["rejected_invalid"] += 1
                _shrink_dr()
                return
            invalid_pre = _structure_error(a_trial, rewrite_point_group=True)
            if invalid_pre is not None:
                profile_counters["rejected_invalid"] += 1
                _shrink_dr()
                log_debug_v(
                    logger,
                    "Iteration %d: rejecting pre-relax trial structure (%s)",
                    iteration,
                    invalid_pre,
                    verbosity=verbosity,
                )
                return

            if not _attach_exact_pg(a_trial):
                profile_counters["rejected_invalid"] += 1
                log_debug_v(
                    logger,
                    "Iteration %d: rejecting trial (cannot attach point-group "
                    "projection)",
                    iteration,
                    verbosity=verbosity,
                )
                return

            # PointGroupProjection cannot serialize to ASE DB; hold it across insert.
            saved_pg_constraints = (
                list(a_trial.constraints) if exact_pg is not None else None
            )
            if exact_pg is not None:
                _strip_exact_pg(a_trial)

            def _insert_trial_unrelaxed(_t: Atoms = a_trial, _d: str = desc) -> Any:
                return da.add_unrelaxed_candidate(_t, description=_d)

            t_ins0 = perf_counter()
            database_retry(
                _insert_trial_unrelaxed,
                config=PRESET_HPC,
            )
            dt_ins = perf_counter() - t_ins0
            accumulate_timing(profile_timings, "offspring_unrelaxed_insert_s", dt_ins)
            if saved_pg_constraints is not None:
                a_trial.set_constraint(saved_pg_constraints)

            t_rel0 = perf_counter()
            try:
                e_trial = perform_local_relaxation(
                    a_trial,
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
                _strip_exact_pg(a_trial)
            dt_rel = perf_counter() - t_rel0
            accumulate_timing(profile_timings, "offspring_local_relaxation_s", dt_rel)
            if is_penalty_energy(float(e_trial)) or not bool(
                np.all(np.isfinite(a_trial.get_positions()))
            ):
                profile_counters["rejected_invalid"] += 1
                _shrink_dr()
                trial_confid = a_trial.info.get("confid")
                if trial_confid is not None:
                    database_retry(
                        functools.partial(da.kill_candidate, int(trial_confid)),
                        config=PRESET_HPC,
                    )
                logger.warning(
                    "Iteration %d: rejecting trial with failed/non-finite relaxation "
                    "output (energy=%r)",
                    iteration,
                    e_trial,
                )
                return
            invalid = _structure_error(a_trial, rewrite_point_group=False)
            if invalid is not None:
                # A single invalid trial must not abort the whole run: count it as
                # rejected and continue with the next move.
                profile_counters["rejected_invalid"] += 1
                trial_confid = a_trial.info.get("confid")
                if trial_confid is not None:
                    database_retry(
                        functools.partial(da.kill_candidate, int(trial_confid)),
                        config=PRESET_HPC,
                    )
                log_debug_v(
                    logger,
                    "Iteration %d: rejecting invalid trial structure (%s)",
                    iteration,
                    invalid,
                    verbosity=verbosity,
                )
                return
            # Don't inherit ga_eligible=False from an invalid initial seed.
            set_tags(
                a_trial,
                ga_eligible=True,
                **_run_metadata_extras(),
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
                rm_lr = 0.25 / ((iteration + 4.0) ** 0.5)
                # same_basin=1 -> increase dr; same_basin=0 -> decrease dr toward 45% same-basin
                dr_base = float(
                    np.clip(
                        dr_base * np.exp(rm_lr * ((1.0 if same_basin else 0.0) - 0.45)),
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
                        else 0.80 * uphill_ema + 0.20 * uphill_mag
                    )
                    # Target ~45% uphill Metropolis acceptance: T = |dE| / (-ln 0.45)
                    temp_val = float(np.clip(1.25 * uphill_ema, auto_temp_min, 5.0))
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
            result_minima, fitness_strategy, logger, verbosity=verbosity
        )

        _finish_bh_timing()
        return result_minima

    except BaseException:
        exc_occurred = True
        raise

    finally:
        close_data_connection(da, rollback=exc_occurred)
