"""Simple optimization for 1-2 atom clusters.

This module provides a minimal optimization approach for very small clusters
(1-2 atoms) where Basin Hopping is unnecessary. For these cases, there's only
one meaningful structure to optimize, so we just perform a single local
optimization without iterations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import LBFGS
from ase.optimize.optimize import Optimizer

from scgo.algorithms.ga_common import (
    bootstrap_unrelaxed_seed_candidate,
    collect_run_minima,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    is_auto_sentinel,
    is_penalty_energy,
)
from scgo.database import close_data_connection, setup_database
from scgo.database.sync import PRESET_HPC, database_retry
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.symmetry.constraints import (
    attach_point_group_constraint,
    strip_point_group_constraints,
)
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
from scgo.system_types import (
    AdsorbateDefinition,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    validate_minimum_structure,
)
from scgo.utils.geometry_math import random_unit_vector
from scgo.utils.helpers import (
    calculator_detached,
    perform_local_relaxation,
)
from scgo.utils.logging import get_logger, log_debug_v, log_info_v
from scgo.utils.rng_helpers import create_child_rng, ensure_rng_or_create
from scgo.utils.search_budget import auto_niter_local_relaxation
from scgo.utils.validation import (
    validate_atoms,
    validate_calculator_attached,
    validate_integer,
    validate_positive,
)

logger = get_logger(__name__)

# Atoms closer than this (Å) are effectively coincident: the local relaxation
# would see non-finite forces, so a covalent-sum displacement is applied.
_COINCIDENT_ATOM_TOLERANCE = 1e-3


def _break_coincident_atoms(
    atoms: Atoms,
    rng: np.random.Generator,
) -> bool:
    """Separate coincident atoms to their equilibrium covalent bond sum ``r_0 + r_1``."""
    if len(atoms) < 2:
        return False
    positions = atoms.get_positions()
    distance = float(np.linalg.norm(positions[1] - positions[0]))
    if distance >= _COINCIDENT_ATOM_TOLERANCE:
        return False

    syms = atoms.get_chemical_symbols()
    target_sep = get_covalent_radius(syms[0]) + get_covalent_radius(syms[1])
    direction = random_unit_vector(rng)
    positions[1] = positions[0] + direction * target_sep
    atoms.set_positions(positions)
    return True


def simple_go(
    atoms: Atoms,
    output_dir: str,
    rng: np.random.Generator,
    niter: int | str = 1,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    niter_local_relaxation: int | str = DEFAULT_LOCAL_RELAX_STEPS,
    optimizer: type[Optimizer] = LBFGS,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    system_type: SystemType = "gas_cluster",
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    n_slab: int | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    enforce_adsorbate_subgraph_integrity: bool = True,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    logfile: str | None = None,
    trajectory: str | None = None,
) -> list[tuple[float, Atoms]]:
    """Simple local optimization for 1-2 atom clusters.

    Performs a single local optimization without Basin Hopping iterations.

    Args:
        atoms: Initial Atoms object representing the cluster. Calculator must be attached.
        output_dir: Directory where ASE database will be stored.
        rng: Random number generator (numpy.random.Generator). Required. Used to
            break a degenerate (coincident-atom) starting geometry reproducibly.
        niter: Accepted for signature parity with the other optimizers and
            ignored; exactly one local relaxation is performed. Default 1.
        fmax: Maximum force criterion for convergence (eV/Å). Default 0.05.
        niter_local_relaxation: Maximum steps for each local relaxation. Default 250.
        optimizer: ASE optimizer class (e.g., BFGS) for local relaxations. Default LBFGS.
        verbosity: Verbosity level (0=quiet, 1=normal, 2=debug, 3=trace). Default 1.
            Gates the progress/diagnostic logging emitted by this function.
        run_id: Optional run id for database provenance (same as other optimizers).
        clean: If True, remove an existing database in the trial directory.
        system_type: Structural gate system type (default ``gas_cluster``).
        logfile: Optional ASE optimizer logfile path.
        trajectory: Optional ASE optimizer trajectory path.

    Returns:
        List of (energy, Atoms) tuples for local minima found. With
        ``clean=False``, this is every relaxed row already in the trial
        database (same ``get_all_relaxed_candidates`` +
        :func:`~scgo.utils.helpers.extract_minima_from_database` contract as
        BH/GA), so prior runs in the same ``.db`` can appear alongside the
        structure just optimized. Downstream ``run_trials`` dedupes via
        :func:`~scgo.utils.helpers.filter_unique_minima`. Typically a single
        structure when ``clean=True`` or the DB is empty.

    Raises:
        SCGOValidationError: If atoms is not an ASE Atoms object, no calculator
            is attached, fmax is not positive, or the cluster is not 1-2 atoms.
    """
    validate_atoms(atoms)
    calculator = validate_calculator_attached(atoms, "simple optimization")
    validate_positive("fmax", fmax, strict=True)
    if is_auto_sentinel(niter_local_relaxation, include_none=False):
        niter_local_relaxation = auto_niter_local_relaxation(
            atoms.get_chemical_symbols(),
            system_type=system_type,
            fmax=float(fmax),
            adsorbate_definition=adsorbate_definition,
        )
    validate_integer("niter_local_relaxation", niter_local_relaxation)
    niter_local_relaxation = int(niter_local_relaxation)
    validate_positive("niter_local_relaxation", niter_local_relaxation, strict=True)
    rng = ensure_rng_or_create(rng)

    n_atoms = len(atoms)
    if n_atoms < 1 or n_atoms > 2:
        raise SCGOValidationError(
            f"simple_go only supports 1-2 atoms, got {n_atoms} atoms"
        )

    relaxation_kwargs: dict[str, Any] = {}
    if logfile is not None:
        relaxation_kwargs["logfile"] = logfile
    if trajectory is not None:
        relaxation_kwargs["trajectory"] = trajectory
    db_file = str(Path(output_dir).resolve() / "simple_go.db")
    db_preexisted = not clean and os.path.exists(db_file)
    # Detach calculator temporarily for DB setup to avoid pickling issues
    with calculator_detached(atoms):
        da = setup_database(
            output_dir,
            "simple_go.db",
            atoms,
            initial_candidate=None if db_preexisted else atoms,
            remove_existing=clean,
            run_id=run_id,
        )

    log_info_v(
        logger,
        "Performing simple optimization for %d-atom cluster",
        n_atoms,
        verbosity=verbosity,
    )

    exc_occurred = False
    try:
        a_optimized = bootstrap_unrelaxed_seed_candidate(
            da,
            atoms,
            db_preexisted=db_preexisted,
            run_id=run_id,
        )
        if _break_coincident_atoms(a_optimized, create_child_rng(rng)):
            logger.warning(
                "Coincident atoms in starting geometry: applied a random "
                "symmetry-breaking displacement before relaxation"
            )
        exact_pg = (
            normalize_point_group(target_point_group)
            if enforce_exact_symmetry(system_type)
            else None
        )
        if exact_pg is not None:
            try:
                attach_point_group_constraint(
                    a_optimized,
                    point_group=exact_pg,
                    tol=symmetry_tol,
                    n_slab=n_slab if n_slab is not None else 0,
                    adsorbate_definition=adsorbate_definition,
                )
            except SCGOValidationError as exc:
                pg_confid = a_optimized.info.get("confid")
                if pg_confid is not None:
                    cid = int(pg_confid)
                    database_retry(
                        lambda: da.kill_candidate(cid),
                        config=PRESET_HPC,
                    )
                logger.warning(
                    "simple_go rejecting structure: cannot attach point-group "
                    "projection (%s)",
                    exc,
                )
                return collect_run_minima(
                    da,
                    run_id=run_id,
                    ga_eligible_default=True,
                )
        try:
            energy = perform_local_relaxation(
                a_optimized,
                calculator,
                optimizer,
                fmax,
                niter_local_relaxation,
                assign_penalty_on_non_finite=False,
                **relaxation_kwargs,
            )
        finally:
            if exact_pg is not None:
                strip_point_group_constraints(a_optimized)
        log_debug_v(
            logger,
            "Simple optimization finished (energy: %.4f eV)",
            energy,
            verbosity=verbosity,
        )

        is_valid = True
        if is_penalty_energy(float(energy)) or not bool(
            np.all(np.isfinite(a_optimized.get_positions()))
        ):
            is_valid = False
            logger.warning(
                "simple_go rejecting failed/non-finite relaxation output (energy=%r)",
                energy,
            )
        else:
            try:
                n_slab_deposit: int | None = None
                from scgo.system_types.policy import get_system_policy

                if (
                    get_system_policy(system_type).slab_is_search_target
                    and surface_config is not None
                ):
                    from scgo.surface.partition import resolve_slab_search_partition

                    n_slab_deposit = int(
                        resolve_slab_search_partition(surface_config).n_fixed
                    )
                validate_minimum_structure(
                    a_optimized,
                    system_type=system_type,
                    surface_config=surface_config,
                    n_slab=n_slab,
                    adsorbate_definition=adsorbate_definition,
                    rewrite_point_group=False,
                    validation=StructureValidationPolicy.from_search_flags(
                        connectivity_factor=connectivity_factor,
                        cluster_adsorbate_config=cluster_adsorbate_config,
                        allow_cluster_fragmentation=allow_cluster_fragmentation,
                        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
                        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
                        n_slab_deposit=n_slab_deposit,
                        target_point_group=target_point_group,
                        symmetry_tol=symmetry_tol,
                        symmetry_rmsd_max=symmetry_rmsd_max,
                    ),
                )
            except SCGOValidationError as exc:
                is_valid = False
                logger.warning(
                    "simple_go rejecting invalid relaxed structure (%s)", exc
                )

        if is_valid:
            set_tags(a_optimized, ga_eligible=True, run_id=run_id)
            database_retry(
                lambda: da.add_relaxed_step(a_optimized),
                config=PRESET_HPC,
            )
        else:
            rejected_confid = a_optimized.info.get("confid")
            if rejected_confid is not None:
                cid = int(rejected_confid)
                database_retry(
                    lambda: da.kill_candidate(cid),
                    config=PRESET_HPC,
                )

        all_minima = collect_run_minima(
            da,
            run_id=run_id,
            ga_eligible_default=True,
        )
        return all_minima

    except BaseException:
        exc_occurred = True
        raise

    finally:
        close_data_connection(da, rollback=exc_occurred)
