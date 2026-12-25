"""Start generators for gas-phase clusters, supported clusters, and mobile slabs."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase_ga.startgenerator import StartGenerator
from numpy.random import Generator

from scgo.algorithms.partition_metadata import _copy_adsorbate_fragment_template
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    mobile_too_close_no_copy,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _get_cached_slab_clash_checker,
    mobile_is_connected,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_SOFT_RELIEF_MAX_STEPS,
    project_steric_and_connectivity,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.hierarchical import (
    build_hierarchical_core_fragment_cluster,
    build_hierarchical_core_fragment_cluster_batch,
)
from scgo.constants import (
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_SLAB_RATTLE_STRENGTH_A,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization import create_initial_cluster, create_initial_cluster_batch
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import (
    create_deposited_cluster,
    create_deposited_cluster_batch,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    SystemType,
    get_system_policy,
)
from scgo.utils.geometry_math import pairwise_distances as _pw_dist
from scgo.utils.helpers import copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import resolve_n_jobs
from scgo.utils.phase_logging import log_phase_header
from scgo.utils.rng_helpers import ensure_rng_or_create
from scgo.utils.site_counts import record_site_type

logger = get_logger(__name__)

_SLAB_RATTLE_MIN_SIGMA_A: float = 1e-4


class _BaseStartGenerator(StartGenerator):
    """Shared batch-serving and calculator-attachment scaffolding for GA start generators."""

    rng: Generator
    calculator: Calculator | None
    population_size: int | None
    verbosity: int
    _candidate_count: int
    _candidate_batch: list[Atoms] | None

    def _init_base(
        self,
        *,
        rng: np.random.Generator | None,
        calculator: Calculator | None,
        population_size: int | None,
        verbosity: int,
    ) -> None:
        self.rng = ensure_rng_or_create(rng)
        self.calculator = calculator
        self.population_size = population_size
        self.verbosity = verbosity
        self._candidate_count = 0
        self._candidate_batch = None

    def _init_adsorbate_and_symmetry(
        self,
        *,
        composition: list[str],
        previous_search_glob: str,
        n_jobs: int | None,
        adsorbate_definition: AdsorbateDefinition | None,
        adsorbate_fragment_template: AdsorbateFragmentInput | None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None,
        target_point_group: str | None,
        symmetry_tol: float,
        symmetry_rmsd_max: float,
        sites_per_core: int,
    ) -> None:
        self.composition: list[str] = composition
        self.previous_search_glob: str = previous_search_glob
        self.n_jobs: int = resolve_n_jobs(n_jobs)
        self.adsorbate_definition = adsorbate_definition
        self.adsorbate_fragment_template = _copy_adsorbate_fragment_template(
            adsorbate_fragment_template
        )
        self.cluster_adsorbate_config = cluster_adsorbate_config
        self.target_point_group = target_point_group
        self.symmetry_tol = float(symmetry_tol)
        self.symmetry_rmsd_max = float(symmetry_rmsd_max)
        self.sites_per_core: int = max(1, int(sites_per_core))
        self._batch_site_type_counts: dict[str, int] = {
            "vertex": 0,
            "edge": 0,
            "facet": 0,
        }

    def _pop_batch_candidate(self) -> Atoms | None:
        if self._candidate_batch is not None and self._candidate_count < len(
            self._candidate_batch
        ):
            atoms = self._candidate_batch[self._candidate_count]
            self._candidate_count += 1
            return atoms
        return None

    def _finalize_candidate(self, atoms: Atoms | None) -> Atoms:
        if atoms is None:
            raise SCGORuntimeError(
                "StartGenerator failed to produce a valid Atoms object"
            )
        if self.calculator is not None:
            atoms.calc = self.calculator
        return atoms


class ClusterStartGenerator(_BaseStartGenerator):
    """StartGenerator creating initial gas-phase clusters or cluster-adsorbate seeds."""

    def __init__(
        self,
        composition: list[str],
        vacuum: float,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        mode: str = "smart",
        previous_search_glob: str = DEFAULT_DB_GLOB,
        n_jobs: int | None = None,
        *,
        system_type: SystemType = "gas_cluster",
        adsorbate_definition: AdsorbateDefinition | None = None,
        adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        max_hierarchical_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
        verbosity: int = 1,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        fixed_core: Atoms | None = None,
        sites_per_core: int = 1,
    ) -> None:
        st_pol = get_system_policy(system_type)
        if st_pol.uses_surface:
            raise SCGOValidationError(
                "ClusterStartGenerator is for gas-phase runs only"
            )
        if not st_pol.has_adsorbate and (
            adsorbate_definition is not None
            or adsorbate_fragment_template is not None
            or cluster_adsorbate_config is not None
        ):
            raise SCGOValidationError(
                "adsorbate_definition, adsorbate_fragment_template, and "
                "cluster_adsorbate_config are only valid for system_type=gas_cluster_adsorbate"
            )
        if (
            adsorbate_fragment_template is not None
            or cluster_adsorbate_config is not None
        ) and adsorbate_definition is None:
            raise SCGOValidationError(
                "adsorbate_fragment_template and cluster_adsorbate_config require "
                "adsorbate_definition"
            )
        if st_pol.has_adsorbate and adsorbate_definition is None:
            raise SCGOValidationError(
                "adsorbate_definition is required in ClusterStartGenerator for "
                "system_type=gas_cluster_adsorbate"
            )

        self._init_base(
            rng=rng,
            calculator=calculator,
            population_size=population_size,
            verbosity=verbosity,
        )
        self._init_adsorbate_and_symmetry(
            composition=composition,
            previous_search_glob=previous_search_glob,
            n_jobs=n_jobs,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_template=adsorbate_fragment_template,
            cluster_adsorbate_config=cluster_adsorbate_config,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            sites_per_core=sites_per_core,
        )
        self.vacuum: float = vacuum
        self.mode: str = mode
        self.system_type: SystemType = system_type
        self.max_hierarchical_attempts: int = max_hierarchical_attempts
        self._hierarchical: bool = bool(adsorbate_definition is not None)
        self.fixed_core: Atoms | None = (
            copy_atoms(fixed_core) if fixed_core is not None else None
        )
        if st_pol.has_adsorbate and self.adsorbate_fragment_template is None:
            raise SCGOValidationError(
                "adsorbate_fragment_template is required for hierarchical "
                "gas_cluster_adsorbate initialization."
            )

        if population_size is not None:
            log_phase_header(logger, "Population initialization", verbosity=verbosity)
            if self._hierarchical and adsorbate_definition is not None:
                self._candidate_batch = build_hierarchical_core_fragment_cluster_batch(
                    adsorbate_definition,
                    self.rng,
                    self.previous_search_glob,
                    self.adsorbate_fragment_template,
                    self.cluster_adsorbate_config,
                    cluster_init_vacuum=self.vacuum,
                    init_mode=self.mode,
                    n_structures=population_size,
                    max_placement_attempts=self.max_hierarchical_attempts,
                    batch_site_counts=self._batch_site_type_counts,
                    n_jobs=self.n_jobs,
                    verbosity=verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                    fixed_core=self.fixed_core,
                    sites_per_core=self.sites_per_core,
                )
            else:
                self._candidate_batch = create_initial_cluster_batch(
                    composition=composition,
                    n_structures=population_size,
                    rng=self.rng,
                    vacuum=vacuum,
                    previous_search_glob=previous_search_glob,
                    mode=mode,
                    n_jobs=self.n_jobs,
                    verbosity=verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                )

    def get_new_candidate(self) -> Atoms:
        """Generate a single new, random cluster candidate."""
        atoms = self._pop_batch_candidate()
        if atoms is None:
            if self._hierarchical and self.adsorbate_definition is not None:
                atoms = build_hierarchical_core_fragment_cluster(
                    self.adsorbate_definition,
                    self.rng,
                    self.previous_search_glob,
                    self.adsorbate_fragment_template,
                    self.cluster_adsorbate_config,
                    cluster_init_vacuum=self.vacuum,
                    init_mode=self.mode,
                    max_placement_attempts=self.max_hierarchical_attempts,
                    batch_site_counts=self._batch_site_type_counts,
                    verbosity=self.verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                    fixed_core=self.fixed_core,
                )
                if atoms is None:
                    raise SCGORuntimeError(
                        "ClusterStartGenerator: hierarchical gas seed could not be placed; "
                        "increase max_hierarchical_attempts or relax ClusterAdsorbateConfig."
                    )
                record_site_type(
                    self._batch_site_type_counts, get_tag(atoms, "adsorbate_site_type")
                )
            else:
                atoms = create_initial_cluster(
                    self.composition,
                    vacuum=self.vacuum,
                    rng=self.rng,
                    previous_search_glob=self.previous_search_glob,
                    mode=self.mode,
                    verbosity=self.verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                )
        return self._finalize_candidate(atoms)


class SurfaceClusterStartGenerator(_BaseStartGenerator):
    """StartGenerator for slab + adsorbate cluster using :mod:`scgo.surface.deposition`."""

    def __init__(
        self,
        composition: list[str],
        slab: Atoms,
        surface_config: SurfaceSystemConfig,
        blmin: dict,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        previous_search_glob: str = DEFAULT_DB_GLOB,
        n_jobs: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
        adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        verbosity: int = 1,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        fixed_deposited_core: Atoms | None = None,
        sites_per_core: int = 1,
    ) -> None:
        self._init_base(
            rng=rng,
            calculator=calculator,
            population_size=population_size,
            verbosity=verbosity,
        )
        self._init_adsorbate_and_symmetry(
            composition=composition,
            previous_search_glob=previous_search_glob,
            n_jobs=n_jobs,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_template=adsorbate_fragment_template,
            cluster_adsorbate_config=cluster_adsorbate_config,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            sites_per_core=sites_per_core,
        )
        self.slab = copy_atoms(slab)
        self.surface_config = surface_config
        self.blmin = blmin
        self.fixed_deposited_core: Atoms | None = (
            copy_atoms(fixed_deposited_core)
            if fixed_deposited_core is not None
            else None
        )

        if population_size is not None:
            log_phase_header(logger, "Population initialization", verbosity=verbosity)
            self._candidate_batch = create_deposited_cluster_batch(
                composition=composition,
                slab=self.slab,
                blmin=blmin,
                n_structures=population_size,
                rng=self.rng,
                config=surface_config,
                previous_search_glob=previous_search_glob,
                n_jobs=self.n_jobs,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_template=self.adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                batch_site_counts=self._batch_site_type_counts,
                verbosity=verbosity,
                target_point_group=self.target_point_group,
                symmetry_tol=self.symmetry_tol,
                symmetry_rmsd_max=self.symmetry_rmsd_max,
                fixed_deposited_core=self.fixed_deposited_core,
                sites_per_core=self.sites_per_core,
            )

    def get_new_candidate(self) -> Atoms:
        atoms = self._pop_batch_candidate()
        if atoms is None:
            atoms = create_deposited_cluster(
                self.composition,
                self.slab,
                self.blmin,
                self.rng,
                self.surface_config,
                previous_search_glob=self.previous_search_glob,
                adsorbate_definition=self.adsorbate_definition,
                adsorbate_fragment_template=self.adsorbate_fragment_template,
                cluster_adsorbate_config=self.cluster_adsorbate_config,
                batch_site_counts=self._batch_site_type_counts,
                verbosity=self.verbosity,
                target_point_group=self.target_point_group,
                symmetry_tol=self.symmetry_tol,
                symmetry_rmsd_max=self.symmetry_rmsd_max,
                fixed_deposited_core=self.fixed_deposited_core,
            )
            if atoms is None:
                raise SCGORuntimeError(
                    "SurfaceClusterStartGenerator could not place a valid structure; "
                    "increase max_placement_attempts or height range."
                )
            record_site_type(
                self._batch_site_type_counts, get_tag(atoms, "adsorbate_site_type")
            )
        return self._finalize_candidate(atoms)


def rattle_mobile_slab_positions(
    slab: Atoms,
    *,
    n_fixed: int,
    rattle_strength: float,
    rng: Generator,
    blmin: dict | None = None,
    check_connectivity: bool = False,
    surface_normal_axis: int = 2,
) -> Atoms:
    """Rattle mobile top-layer slab atoms with nearest-neighbor scaling + steric projection."""
    atoms = copy_atoms(slab)
    n_total = len(atoms)
    if n_fixed < 0 or n_fixed >= n_total or rattle_strength <= 0.0:
        return atoms
    base_pos = atoms.get_positions()
    nums = atoms.get_atomic_numbers()
    eff_blmin = (
        blmin
        if blmin is not None
        else build_blmin_from_zs(nums, ratio=BLMIN_RATIO_DEFAULT)
    )
    use_mic = bool(np.any(atoms.pbc))

    mob_pos = base_pos[n_fixed:]
    d_mat = _pw_dist(mob_pos, base_pos, cell=atoms.cell, pbc=atoms.pbc, use_mic=use_mic)
    d_mat_masked = np.where(d_mat > 1e-6, d_mat, np.inf)
    finite_nn = d_mat_masked[np.isfinite(d_mat_masked)]
    d_nn = float(np.median(np.min(d_mat_masked, axis=1))) if finite_nn.size else 2.5
    mean_blmin = float(np.mean(list(eff_blmin.values()))) if eff_blmin else 1.5
    sigma = min(
        float(rattle_strength), 0.15 * d_nn, 0.35 * max(0.05, d_nn - mean_blmin)
    )

    pos = base_pos.copy()
    pos[n_fixed:] += rng.normal(
        0.0, max(sigma, _SLAB_RATTLE_MIN_SIGMA_A), size=mob_pos.shape
    )
    fixed_slab = slab[:n_fixed] if n_fixed > 0 else None
    projected_mob = project_steric_and_connectivity(
        pos[n_fixed:],
        nums[n_fixed:],
        eff_blmin,
        cell=atoms.cell,
        pbc=atoms.pbc,
        slab=fixed_slab,
        test_dist_to_slab=n_fixed > 0,
        use_mic=use_mic,
        check_connectivity=check_connectivity,
        surface_normal_axis=int(surface_normal_axis),
        max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
        rng=rng,
    )
    pos[n_fixed:] = projected_mob
    atoms.set_positions(pos)
    return atoms


class SurfaceSlabStartGenerator(_BaseStartGenerator):
    """StartGenerator for bare slab search: rattle top-layer atoms of a fixed slab."""

    def __init__(
        self,
        slab: Atoms,
        *,
        n_fixed: int,
        rattle_strength: float | None = None,
        surface_normal_axis: int = 2,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        verbosity: int = 1,
    ) -> None:
        self._init_base(
            rng=rng,
            calculator=calculator,
            population_size=population_size,
            verbosity=verbosity,
        )
        self.slab = copy_atoms(slab)
        self.n_fixed = int(n_fixed)
        if self.n_fixed < 0 or self.n_fixed >= len(self.slab):
            raise SCGOValidationError(
                f"SurfaceSlabStartGenerator: n_fixed={self.n_fixed} invalid for "
                f"len(slab)={len(self.slab)}"
            )
        if rattle_strength is None:
            mobile_syms = self.slab.get_chemical_symbols()[self.n_fixed :]
            d_cov = mean_covalent_bond_length(mobile_syms)
            self.rattle_strength = float(
                DEFAULT_SLAB_RATTLE_STRENGTH_A
                * (d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A)
            )
        else:
            self.rattle_strength = float(rattle_strength)
        self._blmin = build_blmin_from_zs(self.slab.numbers, ratio=BLMIN_RATIO_DEFAULT)
        self._use_mic = bool(np.any(self.slab.pbc))
        self._mobile_numbers = self.slab.numbers[self.n_fixed :]
        mobile_template = self.slab[self.n_fixed :]
        self._check_mobile_clashes = not self._mobile_self_clashes(
            mobile_template.positions
        )
        self._check_mobile_connectivity = mobile_is_connected(
            mobile_template,
            use_mic=self._use_mic,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        self._slab_clash_checker: SlabClashChecker | None = None
        if self.n_fixed > 0:
            checker = _get_cached_slab_clash_checker(
                self.slab[: self.n_fixed], self._blmin
            )
            if not checker.is_too_close(
                self._mobile_numbers, mobile_template.positions
            ):
                self._slab_clash_checker = checker
        n_pop = int(population_size) if population_size is not None else 1
        self._is_multimetallic = len(set(self._mobile_numbers.tolist())) > 1
        self._surface_normal_axis = int(surface_normal_axis)
        log_phase_header(logger, "Population initialization", verbosity=verbosity)
        self._candidate_batch = [
            self._make_candidate(slot_idx=slot_idx) for slot_idx in range(max(n_pop, 1))
        ]

    def _diversify_alloy_ordering(self, atoms: Atoms, slot_idx: int) -> Atoms:
        """Permute mobile lattice sites on multimetallic slabs (slot 0 keeps input)."""
        n_mob = len(self._mobile_numbers)
        if not self._is_multimetallic or slot_idx == 0 or n_mob < 2:
            return atoms
        cand = copy_atoms(atoms)
        pos = cand.get_positions()
        mob_pos = pos[self.n_fixed :].copy()
        mob_nums = self._mobile_numbers
        unique_z = sorted(set(mob_nums.tolist()))
        mode = (slot_idx - 1) % 3
        if mode == 0:
            mob_pos = mob_pos[self.rng.permutation(n_mob)]
        elif mode == 1:
            target_z = unique_z[((slot_idx - 1) // 3) % len(unique_z)]
            z_order = np.argsort(mob_pos[:, self._surface_normal_axis])[::-1]
            target_idx = np.flatnonzero(mob_nums == target_z)
            other_idx = np.flatnonzero(mob_nums != target_z)
            self.rng.shuffle(target_idx)
            self.rng.shuffle(other_idx)
            reordered = np.empty_like(mob_pos)
            reordered[target_idx] = mob_pos[z_order[: len(target_idx)]]
            reordered[other_idx] = mob_pos[z_order[len(target_idx) :]]
            mob_pos = reordered
        else:
            for _ in range(max(1, int(round(0.35 * n_mob)))):
                i, j = self.rng.choice(n_mob, size=2, replace=False)
                if mob_nums[int(i)] != mob_nums[int(j)]:
                    mob_pos[[int(i), int(j)]] = mob_pos[[int(j), int(i)]]

        projected = project_steric_and_connectivity(
            mob_pos,
            mob_nums,
            self._blmin,
            cell=cand.cell,
            pbc=cand.pbc,
            slab=self.slab[: self.n_fixed] if self.n_fixed > 0 else None,
            test_dist_to_slab=self.n_fixed > 0,
            use_mic=self._use_mic,
            check_connectivity=self._check_mobile_connectivity,
            surface_normal_axis=self._surface_normal_axis,
            max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
            margin=DEFAULT_LOCAL_RELIEF_MARGIN,
            rng=self.rng,
        )
        pos[self.n_fixed :] = projected
        cand.set_positions(pos)
        return cand if self._mobile_candidate_ok(cand, projected) else atoms

    def _mobile_self_clashes(self, mobile_pos: np.ndarray) -> bool:
        return mobile_too_close_no_copy(
            self._mobile_numbers, mobile_pos, self.slab.pbc, self.slab.cell, self._blmin
        )

    def _mobile_candidate_ok(self, atoms: Atoms, mobile_pos: np.ndarray) -> bool:
        if self._check_mobile_clashes and self._mobile_self_clashes(mobile_pos):
            return False
        if (
            self._slab_clash_checker is not None
            and self._slab_clash_checker.is_too_close(self._mobile_numbers, mobile_pos)
        ):
            return False
        return not self._check_mobile_connectivity or mobile_is_connected(
            atoms[self.n_fixed :],
            use_mic=self._use_mic,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

    def _make_candidate(self, *, slot_idx: int = 0) -> Atoms:
        base_slab = self._diversify_alloy_ordering(self.slab, slot_idx)
        strengths = (
            (self.rattle_strength, 5e-3)
            if self.rattle_strength > 5e-3
            else (self.rattle_strength,)
        )
        for strength in strengths:
            atoms = rattle_mobile_slab_positions(
                base_slab,
                n_fixed=self.n_fixed,
                rattle_strength=strength,
                rng=self.rng,
                blmin=self._blmin,
                check_connectivity=self._check_mobile_connectivity,
                surface_normal_axis=self._surface_normal_axis,
            )
            if self._mobile_candidate_ok(atoms, atoms.get_positions()[self.n_fixed :]):
                return atoms
        fallback = copy_atoms(base_slab)
        if self.rattle_strength > 0.0:
            pos = fallback.get_positions()
            pos[self.n_fixed :] += self.rng.normal(
                0.0, _SLAB_RATTLE_MIN_SIGMA_A, size=pos[self.n_fixed :].shape
            )
            fallback.set_positions(pos)
            if self._mobile_candidate_ok(fallback, pos[self.n_fixed :]):
                return fallback
        return copy_atoms(base_slab)

    def get_new_candidate(self) -> Atoms:
        atoms = self._pop_batch_candidate()
        if atoms is None:
            slot_idx = self._candidate_count
            self._candidate_count += 1
            atoms = self._make_candidate(slot_idx=slot_idx)
        return self._finalize_candidate(atoms)
