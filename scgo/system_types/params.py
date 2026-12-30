"""TypedDict schemas for GO / optimizer params."""

from __future__ import annotations

from typing import Any, TypedDict

from ase import Atoms

from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.connectivity_factor import ConnectivityFactorInput
from scgo.system_types.policy import ClusterAdsorbateTargetMode


class CalculatorKwargs(TypedDict, total=False):
    """Calculator kwargs in ``params['calculator_kwargs']``."""

    model_name: str
    device: str
    default_dtype: str
    task_name: str
    version: str
    dispersion_xc: str | None
    checkpoint_path: str | None
    non_conservative: bool


class OptimizerSlotParams(TypedDict, total=False):
    """Parameters for one ``optimizer_params`` slot (``simple``, ``bh``, or ``ga``)."""

    optimizer: str
    fmax: float
    niter: int | str
    niter_local_relaxation: int | str
    temperature: float | str
    dr: float | str
    move_fraction: float
    move_strategy: str
    deduplicate: bool
    population_size: int | str
    mutation_probability: float
    offspring_fraction: float
    vacuum: float
    use_adaptive_mutations: bool
    stagnation_trigger: int
    stagnation_full_trigger: int
    aggressive_burst_multiplier: float
    max_mutation_probability: float
    early_stopping_niter: int
    ga_adaptive_retry_enabled: bool
    ga_retry_floor_multiplier: int
    ga_retry_ceiling_multiplier: int
    n_jobs_population_init: int | None
    n_jobs_offspring: int | None
    batch_size: int | None
    relaxer: Any
    torchsim_params: dict[str, Any] | None
    energy_tolerance: float | str
    comparator_tol: float
    comparator_pair_cor_max: float | str
    comparator_n_top: int | None
    comparator_component_weights: dict[str, float] | None
    comparator_cross_weight: float
    fitness_strategy: str | None
    diversity_reference_db: str | None
    diversity_max_references: int | None
    diversity_update_interval: int | None
    previous_search_glob: str | None
    n_slab: int
    write_timing_json: bool
    detailed_timing: bool
    enforce_adsorbate_subgraph_integrity: bool
    freeze_adsorbate_internal_geometry: bool
    freeze_core_geometry: bool
    go_target_mode: ClusterAdsorbateTargetMode


class GLOptimizerParams(TypedDict, total=False):
    """Top-level GO ``params`` / ``go_params`` dict."""

    calculator: str
    calculator_kwargs: CalculatorKwargs
    surface_config: SurfaceSystemConfig
    validate_with_hessian: bool
    fmax_threshold: float
    check_hessian: bool
    imag_freq_threshold: float | str
    optimizer_params: dict[str, OptimizerSlotParams]
    fitness_strategy: str
    diversity_reference_db: str | None
    diversity_max_references: int | None
    diversity_update_interval: int | None
    adsorbate_definition: AdsorbateDefinition
    adsorbate_fragment_template: Atoms | list[Atoms]
    cluster_adsorbate_config: Any
    connectivity_factor: ConnectivityFactorInput | None
    allow_cluster_fragmentation: bool
    allow_adsorbate_surface_detachment: bool
    enforce_adsorbate_subgraph_integrity: bool
    freeze_adsorbate_internal_geometry: bool
    freeze_core_geometry: bool
    go_target_mode: ClusterAdsorbateTargetMode
    target_point_group: str | None
    symmetry_tol: float
    symmetry_rmsd_max: float
    n_jobs: int
    validation_n_jobs: int | None
    seed: int | None
    tag_final_minima: bool
    reference_core: Atoms | None
