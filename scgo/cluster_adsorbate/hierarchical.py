"""Hierarchical (core + rigid fragment) gas-phase cluster building for GA seeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from ase import Atoms
from numpy.random import Generator

from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import resolve_fragment_anchor_and_bond_axis
from scgo.cluster_adsorbate.placement import place_fragments_on_core
from scgo.cluster_adsorbate.sites import get_or_compute_surface_site_candidates
from scgo.constants import (
    DEFAULT_CLUSTER_INIT_VACUUM_A,
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization import (
    BatchInitPlan,
    batch_init_diagnostics_scope,
    create_initial_cluster,
    create_initial_cluster_batch,
    plan_batch_initialization,
)
from scgo.initialization._batch_runner import (
    default_max_extra_cores,
    emit_site_init_diagnostics,
    run_parallel_site_counted_tasks,
    validate_fixed_core_symbols,
)
from scgo.initialization.geometry_helpers import reorder_cluster_to_composition
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    resolve_adsorbate_fragments,
)
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc, copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import resolve_n_jobs
from scgo.utils.rng_helpers import create_child_rng
from scgo.utils.site_counts import (
    record_site_types,
    stamp_site_metadata,
)

logger = get_logger(__name__)

_FIXED_CORE_MAX_RETRIES = 8


def run_core_seeded_fragment_batch(
    *,
    n_structures: int,
    rng: Generator,
    fixed_core: Atoms | None,
    sites_per_core: int,
    build_initial_cores: Callable[[int], list[Atoms]],
    place_on_core: Callable[
        [Atoms, Generator, dict[str, int] | None, bool], Atoms | None
    ],
    build_fresh_core: Callable[[int, Generator], Atoms | None],
    max_extra_cores: int,
    n_jobs: int | None = 1,
    batch_site_counts: dict[str, int] | None = None,
    thread_name_prefix: str = "scgo_batch",
    failure_context: str = "place fragment(s) on seeded core(s)",
    error_message_fn: Callable[[int, int], str] | None = None,
) -> list[Atoms]:
    """Shared core-seeded / multi-site / fresh-core-retry batch placement engine.

    Used by both gas-phase :func:`build_hierarchical_core_fragment_cluster_batch`
    and surface :func:`~scgo.surface.deposition.create_deposited_cluster_batch`.
    """
    if n_structures <= 0:
        return []

    if fixed_core is not None:
        seeded_cores = [copy_atoms(fixed_core) for _ in range(n_structures)]
    else:
        sites_k = max(1, int(sites_per_core))
        n_unique = max(1, (n_structures + sites_k - 1) // sites_k)
        unique_cores = build_initial_cores(n_unique)
        seeded_cores = [copy_atoms(c) for c in unique_cores for _ in range(sites_k)][
            :n_structures
        ]

    results = run_parallel_site_counted_tasks(
        [(core, create_child_rng(rng)) for core in seeded_cores],
        lambda _idx, item, sc, rec: place_on_core(item[0], item[1], sc, rec),
        n_jobs=n_jobs,
        batch_site_counts=batch_site_counts,
        thread_name_prefix=thread_name_prefix,
        failure_context=failure_context,
    )

    if fixed_core is None and max_extra_cores > 0:
        extra_used = 0
        for idx, item in enumerate(results):
            if item is not None:
                continue
            while extra_used < max_extra_cores:
                fresh = build_fresh_core(extra_used, rng)
                extra_used += 1
                if fresh is None:
                    continue
                placed = place_on_core(fresh, rng, batch_site_counts, True)
                if placed is not None:
                    results[idx] = placed
                    break

    completed = sum(1 for item in results if item is not None)
    if completed < n_structures:
        msg = (
            error_message_fn(completed, n_structures)
            if error_message_fn is not None
            else (
                f"Could only generate {completed} of {n_structures} structures "
                "on seeded core(s)."
            )
        )
        raise SCGORuntimeError(msg)
    return cast(list[Atoms], results)


def _place_fragments_on_core(
    core: Atoms,
    fragments: Sequence[Atoms],
    rng: Generator,
    ca: ClusterAdsorbateConfig,
    anchor: int,
    bond_axis: tuple[int, int] | None,
    batch_site_counts: dict[str, int] | None,
    *,
    placement_metadata: dict[str, str] | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> tuple[Atoms, list[str]] | None:
    """Place every fragment onto a single core.

    Previously placed fragments stay fixed and act as clash partners; site
    candidates are computed once for the bare core.

    Returns:
        The combined structure and its per-fragment site types, or ``None`` if
        any fragment cannot be placed (the caller should retry on a fresh core).
    """
    placed = place_fragments_on_core(
        core,
        fragments,
        rng,
        ca,
        anchor_index=anchor,
        bond_axis=bond_axis,
        site_candidates=get_or_compute_surface_site_candidates(
            core,
            dedupe_symmetry_orbits=target_point_group is not None,
            symmetry_tol=symmetry_tol,
        ),
        clash_atoms_for=lambda mobile: mobile,
        initial_mobile=core,
        combine_mobile=concatenate_inherit_cell_pbc,
        batch_site_counts=batch_site_counts,
    )
    if placed is None:
        return None
    combined, site_types = placed
    stamp_site_metadata(
        combined, site_types=site_types, placement_metadata=placement_metadata
    )
    return combined, site_types


def _build_adsorbate_only_cluster(
    fragment_templates: Sequence[Atoms],
    rng: Generator,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    adsorbate_definition: AdsorbateDefinition | None = None,
    max_placement_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    batch_site_counts: dict[str, int] | None = None,
    placement_metadata: dict[str, str] | None = None,
) -> Atoms | None:
    """Place one or more molecular fragments without a metal core.

    Returns:
        The combined fragment structure, or ``None`` if every attempt fails.

    Raises:
        SCGOValidationError: If ``fragment_templates`` is empty.
    """
    if not fragment_templates:
        raise SCGOValidationError(
            "fragment_templates must contain at least one fragment"
        )

    ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    anchor, bond_axis = (
        resolve_fragment_anchor_and_bond_axis(adsorbate_definition)
        if adsorbate_definition is not None
        else (0, None)
    )

    first = copy_atoms(fragment_templates[0])
    first.center()
    if len(fragment_templates) == 1:
        return first

    for _ in range(max_placement_attempts):
        base = copy_atoms(first)
        placed = place_fragments_on_core(
            base,
            fragment_templates[1:],
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=bond_axis,
            site_candidates=None,
            clash_atoms_for=lambda mob: mob,
            initial_mobile=base,
            combine_mobile=concatenate_inherit_cell_pbc,
            batch_site_counts=batch_site_counts,
            update_site_core=True,
            forbid_fragment_recombination=False,
        )
        if placed is not None:
            combined, site_types = placed
            stamp_site_metadata(
                combined, site_types=site_types, placement_metadata=placement_metadata
            )
            record_site_types(batch_site_counts, site_types)
            return combined
    logger.debug(
        "Reached max_placement_attempts=%s in _build_adsorbate_only_cluster",
        max_placement_attempts,
    )
    return None


def _fixed_core_retry_budget(max_placement_attempts: int, n_fragments: int) -> int:
    """Bounded per-slot retry count when placing adsorbates onto a fixed core."""
    requested = int(max_placement_attempts)
    effective = (
        1 if n_fragments <= 1 else min(max(1, requested), _FIXED_CORE_MAX_RETRIES)
    )
    if effective < requested:
        logger.debug(
            "Clamped fixed-core max_placement_attempts from %d to %d (n_fragments=%d)",
            requested,
            effective,
            n_fragments,
        )
    return effective


def build_hierarchical_core_fragment_cluster(
    adsorbate_definition: AdsorbateDefinition,
    rng: Generator,
    previous_search_glob: str,
    fragment_templates: AdsorbatesInput | None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    cluster_init_vacuum: float = DEFAULT_CLUSTER_INIT_VACUUM_A,
    init_mode: str = "smart",
    max_placement_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    batch_site_counts: dict[str, int] | None = None,
    placement_metadata: dict[str, str] | None = None,
    plan: BatchInitPlan | None = None,
    allocation: tuple[str, int | None] | None = None,
    emit_diagnostics: bool = True,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_core: Atoms | None = None,
) -> Atoms | None:
    """Build core cluster, place rigid fragment(s), return gas-phase structure.

    Fragments are placed sequentially on adsorption sites of the metal core,
    with anti-repetition weighting across site types; previously placed
    fragments are kept fixed and are used as clash partners.

    Args:
        plan: Pre-computed :class:`~scgo.initialization.BatchInitPlan` (discovery + allocation) so the
            noisy DB scan runs once per batch instead of once per candidate.
        allocation: Override the ``(strategy, template_index)`` allocation for
            this single core (used with ``plan`` to preserve diversity).
        emit_diagnostics: When ``False``, suppress the per-call diagnostic
            summary (the batch owner emits the aggregate summary).
        verbosity: Verbosity for initialization diagnostic summaries (0-3).

    Returns:
        The combined structure, or ``None`` if every attempt fails.
    """
    core_list = [str(s) for s in adsorbate_definition.core_symbols]
    fragments = resolve_adsorbate_fragments(
        fragment_templates,
        adsorbate_definition,
        context="build_hierarchical_core_fragment_cluster",
    )

    if not core_list:
        return _build_adsorbate_only_cluster(
            fragments,
            rng,
            cluster_adsorbate_config,
            adsorbate_definition=adsorbate_definition,
            max_placement_attempts=max_placement_attempts,
            batch_site_counts=batch_site_counts,
            placement_metadata=placement_metadata,
        )

    ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(adsorbate_definition)
    if fixed_core is not None:
        validate_fixed_core_symbols(fixed_core, core_list)
    outer_attempts = (
        _fixed_core_retry_budget(max_placement_attempts, len(fragments))
        if fixed_core is not None
        else max_placement_attempts
    )
    for attempt in range(outer_attempts):
        if fixed_core is not None:
            core = copy_atoms(fixed_core)
        else:
            core = create_initial_cluster(
                list(core_list),
                vacuum=cluster_init_vacuum,
                rng=rng,
                previous_search_glob=previous_search_glob,
                mode=init_mode,
                plan=plan,
                allocation=allocation,
                emit_diagnostics=(emit_diagnostics and attempt == 0),
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
            )
            core = reorder_cluster_to_composition(core, core_list)
        placed = _place_fragments_on_core(
            core,
            fragments,
            rng,
            ca,
            anchor,
            bond_axis,
            batch_site_counts,
            placement_metadata=placement_metadata,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
        )
        if placed is None:
            continue

        combined, site_types = placed
        record_site_types(batch_site_counts, site_types)
        return combined
    logger.debug(
        "Reached max_placement_attempts=%s in build_hierarchical_core_fragment_cluster",
        max_placement_attempts,
    )
    return None


def build_hierarchical_core_fragment_cluster_batch(
    adsorbate_definition: AdsorbateDefinition,
    rng: Generator,
    previous_search_glob: str,
    fragment_templates: AdsorbatesInput | None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    cluster_init_vacuum: float = DEFAULT_CLUSTER_INIT_VACUUM_A,
    init_mode: str = "smart",
    n_structures: int = 1,
    max_placement_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    batch_site_counts: dict[str, int] | None = None,
    n_jobs: int | None = None,
    plan: BatchInitPlan | None = None,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_core: Atoms | None = None,
    sites_per_core: int = 1,
) -> list[Atoms]:
    """Build an entire batch of hierarchical (core + fragment) clusters.

    Discovery (previous-search DB scan) and strategy allocation run exactly once
    for the whole batch via a shared :class:`~scgo.initialization.BatchInitPlan`, and all metal cores
    are generated in parallel. Fragment placement then runs on each core,
    retrying with freshly generated cores (reusing the same plan) when a
    placement fails.

    This is the discovery-once, parallel counterpart of
    :func:`build_hierarchical_core_fragment_cluster` and must be used for batch
    population initialization so discovery + allocation are not re-run per
    candidate.

    Args:
        n_jobs: Parallelism for core generation; ``None`` uses the project
            default (single worker; opt in with -1/-2 for parallelism).
        plan: Pre-computed :class:`~scgo.initialization.BatchInitPlan`; built here when omitted.
        verbosity: Verbosity for the single aggregate initialization summary
            this function emits (0-3).

    Raises:
        SCGORuntimeError: If fewer than ``n_structures`` structures can be built.
    """
    if n_structures <= 0:
        return []

    core_list = [str(s) for s in adsorbate_definition.core_symbols]
    fragments = resolve_adsorbate_fragments(
        fragment_templates,
        adsorbate_definition,
        context="build_hierarchical_core_fragment_cluster_batch",
    )

    if not core_list:
        out: list[Atoms] = []
        for _ in range(n_structures):
            combined = _build_adsorbate_only_cluster(
                fragments,
                create_child_rng(rng),
                cluster_adsorbate_config,
                adsorbate_definition=adsorbate_definition,
                max_placement_attempts=max_placement_attempts,
                batch_site_counts=batch_site_counts,
            )
            if combined is None:
                raise SCGORuntimeError(
                    "build_hierarchical_core_fragment_cluster_batch: could not place "
                    "adsorbate-only fragments; increase max_placement_attempts."
                )
            out.append(combined)
        return out

    ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(adsorbate_definition)
    if fixed_core is not None:
        validate_fixed_core_symbols(fixed_core, core_list)

    active_plan = plan
    core_kw: dict[str, Any] = {
        "vacuum": cluster_init_vacuum,
        "previous_search_glob": previous_search_glob,
        "mode": init_mode,
        "target_point_group": target_point_group,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
        "verbosity": verbosity,
    }

    n_initial_cores = 0

    def _build_initial_cores(n_unique: int) -> list[Atoms]:
        nonlocal active_plan, n_initial_cores
        n_initial_cores = max(n_initial_cores, int(n_unique))
        if active_plan is None:
            active_plan = plan_batch_initialization(core_list, n_unique, rng, **core_kw)
        raw_cores = create_initial_cluster_batch(
            composition=list(core_list),
            n_structures=n_unique,
            rng=rng,
            n_jobs=n_jobs,
            plan=active_plan,
            emit_diagnostics=False,
            **core_kw,
        )
        return [reorder_cluster_to_composition(c, core_list) for c in raw_cores]

    def _build_fresh_core(extra_idx: int, local_rng: Generator) -> Atoms:
        core = create_initial_cluster(
            list(core_list),
            rng=local_rng,
            plan=active_plan,
            allocation=active_plan.allocation_for(n_initial_cores + extra_idx),  # type: ignore[union-attr]
            emit_diagnostics=False,
            **core_kw,
        )
        return reorder_cluster_to_composition(core, core_list)

    attempts = max(1, int(max_placement_attempts))
    per_slot_retries = (
        _fixed_core_retry_budget(attempts, len(fragments))
        if fixed_core is not None
        else 1
    )
    max_extra_cores = (
        0
        if fixed_core is not None
        else max(0, min(attempts - 1, default_max_extra_cores(n_structures)))
    )

    def _place_on_core(
        base_core: Atoms,
        local_rng: Generator,
        sc_arg: dict[str, int] | None,
        record_counts: bool,
    ) -> Atoms | None:
        for _ in range(per_slot_retries):
            placed = _place_fragments_on_core(
                copy_atoms(base_core) if fixed_core is not None else base_core,
                fragments,
                local_rng,
                ca,
                anchor,
                bond_axis,
                sc_arg,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            if placed is not None:
                combined, site_types = placed
                if record_counts:
                    record_site_types(sc_arg, site_types)
                return combined
        return None

    with batch_init_diagnostics_scope():
        results = run_core_seeded_fragment_batch(
            n_structures=n_structures,
            rng=rng,
            fixed_core=fixed_core,
            sites_per_core=sites_per_core,
            build_initial_cores=_build_initial_cores,
            place_on_core=_place_on_core,
            build_fresh_core=_build_fresh_core,
            max_extra_cores=max_extra_cores,
            n_jobs=resolve_n_jobs(n_jobs),
            batch_site_counts=batch_site_counts,
            error_message_fn=lambda got, target: (
                "build_hierarchical_core_fragment_cluster_batch: could only place "
                f"{got} of {target} structures after retries; increase "
                "max_placement_attempts or relax ClusterAdsorbateConfig."
            ),
        )
        emit_site_init_diagnostics(n_structures, batch_site_counts, verbosity=verbosity)
    return results
