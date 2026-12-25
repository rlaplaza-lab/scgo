"""Hierarchical (core + rigid fragment) gas-phase cluster building for GA seeds."""

from __future__ import annotations

from collections.abc import Sequence

from ase import Atoms
from numpy.random import Generator

from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import (
    resolve_fragment_anchor_and_bond_axis,
    resolve_fragment_local_anchor_and_bond_axis,
)
from scgo.cluster_adsorbate.placement import (
    place_fragment_on_cluster,
    place_fragments_on_core,
)
from scgo.cluster_adsorbate.sites import get_or_compute_surface_site_candidates
from scgo.constants import (
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization import (
    BatchInitPlan,
    create_initial_cluster,
    create_initial_cluster_batch,
    emit_init_diagnostics,
    plan_batch_initialization,
    reset_init_diagnostics,
)
from scgo.initialization.geometry_helpers import reorder_cluster_to_composition
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    resolve_adsorbate_fragments,
)
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc as combine_core_adsorbate,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.phase_logging import format_count_summary
from scgo.utils.rng_helpers import create_child_rng
from scgo.utils.site_counts import record_site_types, stamp_site_metadata

logger = get_logger(__name__)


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
        combine_mobile=combine_core_adsorbate,
        batch_site_counts=batch_site_counts,
    )
    if placed is None:
        return None
    combined, site_types = placed
    stamp_site_metadata(
        combined, site_types=site_types, placement_metadata=placement_metadata
    )
    return combined, site_types


def build_adsorbate_only_cluster(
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
        combined = copy_atoms(first)
        site_core = combined
        within_structure_site_counts: dict[str, int] = {}
        site_types: list[str] = []
        all_ok = True
        for frag_tmpl in fragment_templates[1:]:
            frag_metadata: dict[str, str] = {}
            eff_anchor, eff_bond_axis = resolve_fragment_local_anchor_and_bond_axis(
                frag_tmpl, anchor, bond_axis
            )
            placed = place_fragment_on_cluster(
                site_core,
                frag_tmpl,
                rng,
                ca,
                anchor_index=eff_anchor,
                bond_axis=eff_bond_axis,
                site_core=site_core,
                clash_atoms=combined,
                within_structure_site_counts=within_structure_site_counts,
                batch_site_counts=batch_site_counts,
                placement_metadata=frag_metadata,
            )
            if placed is None:
                all_ok = False
                break
            site_types.append(frag_metadata.get("site_type", "directional_fallback"))
            combined = combine_core_adsorbate(combined, placed)
            site_core = combined
        if all_ok:
            stamp_site_metadata(
                combined, site_types=site_types, placement_metadata=placement_metadata
            )
            record_site_types(batch_site_counts, site_types)
            return combined
    logger.debug(
        "Reached max_placement_attempts=%s in build_adsorbate_only_cluster",
        max_placement_attempts,
    )
    return None


def build_hierarchical_core_fragment_cluster(
    adsorbate_definition: AdsorbateDefinition,
    rng: Generator,
    previous_search_glob: str,
    fragment_templates: AdsorbateFragmentInput | None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    cluster_init_vacuum: float = 8.0,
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
        return build_adsorbate_only_cluster(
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
    if fixed_core is not None and list(fixed_core.get_chemical_symbols()) != core_list:
        raise SCGOValidationError(
            f"fixed_core symbols {fixed_core.get_chemical_symbols()} do not match "
            f"expected core composition {core_list}."
        )
    outer_attempts = (
        (1 if len(fragments) <= 1 else min(max(1, int(max_placement_attempts)), 8))
        if fixed_core is not None
        else max_placement_attempts
    )
    for _ in range(outer_attempts):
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
                emit_diagnostics=emit_diagnostics,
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
    fragment_templates: AdsorbateFragmentInput | None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    cluster_init_vacuum: float = 8.0,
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
    core_list = [str(s) for s in adsorbate_definition.core_symbols]
    fragments = resolve_adsorbate_fragments(
        fragment_templates,
        adsorbate_definition,
        context="build_hierarchical_core_fragment_cluster_batch",
    )

    if not core_list:
        # No metal core: place fragments directly (no DB discovery involved).
        out: list[Atoms] = []
        for _ in range(n_structures):
            combined = build_adsorbate_only_cluster(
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

    reset_init_diagnostics()
    if fixed_core is not None:
        if list(fixed_core.get_chemical_symbols()) != core_list:
            raise SCGOValidationError(
                f"fixed_core symbols {fixed_core.get_chemical_symbols()} do not match "
                f"expected core composition {core_list}."
            )
        cores = [copy_atoms(fixed_core) for _ in range(n_structures)]
    else:
        sites_k = max(1, int(sites_per_core))
        n_unique_cores = max(1, (n_structures + sites_k - 1) // sites_k)
        if plan is None:
            plan = plan_batch_initialization(
                core_list,
                n_unique_cores,
                rng,
                vacuum=cluster_init_vacuum,
                previous_search_glob=previous_search_glob,
                mode=init_mode,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                verbosity=verbosity,
            )
        unique_cores = create_initial_cluster_batch(
            composition=list(core_list),
            n_structures=n_unique_cores,
            rng=rng,
            vacuum=cluster_init_vacuum,
            previous_search_glob=previous_search_glob,
            mode=init_mode,
            n_jobs=n_jobs,
            plan=plan,
            emit_diagnostics=False,
            verbosity=verbosity,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
        )
        cores = [copy_atoms(c) for c in unique_cores for _ in range(sites_k)][
            :n_structures
        ]

    results: list[Atoms] = []
    placement_rng = create_child_rng(rng)
    attempts = max(1, int(max_placement_attempts))
    per_slot_retries = min(attempts, 8) if fixed_core is not None else 1
    extra_cores = 0
    max_extra_cores = (
        0
        if fixed_core is not None
        else max(0, min(attempts - 1, max(4, min(32, n_structures * 2))))
    )
    core_iter = iter(cores)
    while len(results) < n_structures:
        core_opt: Atoms | None = next(core_iter, None)
        if core_opt is None:
            if extra_cores >= max_extra_cores:
                break
            if plan is None:
                raise SCGORuntimeError(
                    "build_hierarchical_core_fragment_cluster_batch: missing "
                    "BatchInitPlan during fresh-core retry."
                )
            core = create_initial_cluster(
                list(core_list),
                rng=placement_rng,
                vacuum=cluster_init_vacuum,
                previous_search_glob=previous_search_glob,
                mode=init_mode,
                plan=plan,
                allocation=plan.allocation_for(extra_cores),
                emit_diagnostics=False,
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
            )
            extra_cores += 1
        else:
            core = core_opt
        if fixed_core is None:
            core = reorder_cluster_to_composition(core, core_list)
        placed = None
        for _ in range(per_slot_retries):
            placed = _place_fragments_on_core(
                copy_atoms(core) if fixed_core is not None else core,
                fragments,
                placement_rng,
                ca,
                anchor,
                bond_axis,
                batch_site_counts,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            if placed is not None:
                break
        if placed is None:
            if fixed_core is not None:
                break
            continue
        combined, site_types = placed
        record_site_types(batch_site_counts, site_types)
        results.append(combined)

    if len(results) < n_structures:
        raise SCGORuntimeError(
            "build_hierarchical_core_fragment_cluster_batch: could only place "
            f"{len(results)} of {n_structures} structures after retries; increase "
            "max_placement_attempts or relax ClusterAdsorbateConfig."
        )

    site_summary = format_count_summary(batch_site_counts) if batch_site_counts else ""
    emit_init_diagnostics(
        n_structures,
        verbosity=verbosity,
        extra=f"site types {site_summary}" if site_summary else "",
    )
    return results
