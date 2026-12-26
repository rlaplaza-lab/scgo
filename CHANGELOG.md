# Changelog

## 0.9.8

### Added

- **Multimetallic GA machinery across all six `SystemType` values**:
  - Enabled core/slab-scoped ``permutation`` and ``shell_swap`` mutations
    (``target_tags=[0]``, ``split_core_tag=True``) with entropy-scaled adaptive
    weights on ``gas_cluster_adsorbate``, ``surface_cluster_adsorbate``, and
    ``surface_adsorbate`` in addition to bare cluster and bare surface searches.
  - Added surface↔subsurface ``ShellSwapMutation`` ranking (combining
    coordination number and normal-axis height) and alloy slab chemical-ordering
    diversification in ``SurfaceSlabStartGenerator`` (preserving slot 0 as the
    input ordering while adding random-permuted, surface-segregated, and
    partially swapped valid homotops).
  - Added validated multi-element template homotop variants (``janus``,
    ``inverted``, ``random``) alongside the default ``core_shell`` ordering in
    ``generate_template_matches``, and enabled alloy slab + adsorbate crossover
    on multimetallic ``surface_adsorbate`` runs.
- **Balanced & surface-aware adsorbate site sampling (`cluster_adsorbate/`, `surface/deposition.py`, `utils/site_counts.py`)**:
  - Switched fragment placement to site-type-first selection with zero-deficit
    short-circuiting and auto-initialized multi-fragment ``batch_site_counts``
    tracking so top, bridge, and hollow sites stay balanced across batches.
  - Added Voronoi-ridge dual bridges (exposing long bridges on ``fcc(110)``
    without adding spurious diagonals on ``fcc(100)`` or graphene), a top-down
    unoccluded surface-atom fallback in ``slab_surface_layer`` for stepped
    surfaces such as ``fcc(211)``, and inverse-frequency chemical-environment
    stratification on multimetallic clusters and slabs.
- **Symmetry-aware seed rescue, Wyckoff growth, and coset replication (`scgo.symmetry.seed_symmetry`)**:
  When ``target_point_group`` is active, ``plan_batch_initialization``,
  ``create_initial_cluster_batch``, ``combine_seeds``, ``combine_and_grow``, and
  ``grow_from_seed`` now unlock symmetry-safe ``exact``, ``seed+growth``, and
  ``template`` initialization instead of forcing every slot to fresh Wyckoff
  assembly:
  - **Exact-composition reuse**: supergroup/exact matches are kept as-is,
    slightly broken seeds are rescued via ``symmetrize_cluster_core`` within
    ``symmetry_rmsd_max`` and validated against clashes/connectivity/GA
    ``blmin``, and genuinely wrong-symmetry seeds are discarded.
  - **Symmetric ``seed+growth``**: seeds satisfying (or snapping to)
    ``target_point_group`` are aligned into the canonical Cotton frame and grown
    by placing remaining ``Delta N`` atoms in ``target_point_group`` Wyckoff
    orbits via rigid-core affine-linear L-BFGS-B packing; large incompatible
    seeds are discarded.
  - **Coset replication & aligned combination**: small low-symmetry seeds
    (including ``C1`` seeds and relaxed dimers) are rescued as rigid motifs on
    Wyckoff sites whenever ``k * counts(S) <= counts(target)`` (jointly packing
    any remaining Wyckoff orbits), and heterogeneous multi-seed combinations
    require compatible centered or coset roles rather than random docking.
  - **PG-filtered templates**: exact polyhedra (with center-singleton support
    for core-shell alloys like ``Au1Pt12``) and ``symmetry:<target_point_group>``
    are filtered at ``symmetry_tol`` and stamped with symmetry tags.

### Changed

- **CPU performance, caching & complexity consolidation (`utils/`, `database/`, `ase_ga_patches/`, `initialization/`, `symmetry/`, `surface/`, `ts_search/`, `calculators/`)**:
  - Added triangle-inequality early exit to MIC evaluation, cached inverse-cell
    periodic wrapping, hybrid Python/NumPy Prim's MST (`dense_mst_from_condensed`),
    single-pass exact MIC mobile self-clash checks (`mobile_self_clash_arrays`),
    array-first mutation and cut-and-splice evaluation, static polyhedral size
    tables, and flattened BLAS/quadratic packing in Wyckoff assembly (~1.3×–2.8×
    CPU speedups across initialization, crossover, and mutations).
  - Introduced thread-safe ``BoundedLRUCache`` across ``geometry_math``,
    ``geometric_prefilter``, ``surface/validation``, ``database/registry``,
    ``metadata/db_stamp``, ``utils/diversity_scorer``, ``cluster_adsorbate/sites``,
    ``symmetry/assembly``, ``ase_ga_patches``, and ``initialization/steric_scoring``;
    unified single-pass MIC block distance computation in ``comparators`` and
    amortized buffer growth in ``DiversityScorer``; switched periodic comparator
    distances to ``pairwise_distances``; vectorized ``_slab_maps_to_itself``,
    ``_rematch_surface_same_species``, ``dedupe_sites_by_point_group_orbits``,
    and inter-fragment validation; added dynamic-programming Wyckoff plan
    sampling (``_free_site_dp`` / ``_get_or_sample_wyckoff_plans``) in
    ``symmetry/assembly.py``; used upper-triangle ``find_mic`` in
    ``_local_distance_fingerprints_mic``; precomputed band pair indices/radii in
    ``validate_initial_neb_path``.
  - Merged ``scgo_metadata`` stamping into ``setup_database``'s open hook;
    cached ``TorchSimPointGroupProjection`` per-bucket tensors and host system
    indices; avoided redundant single-point / prefilter / DB-drain passes in GA
    and NEB; consolidated thin utility modules (``runtime_warnings``,
    ``optimizer_utils``, ``calculator_names``, ``utils/composition``) and shared
    helpers (``derive_child_seed``, ``stamp_site_metadata``, ``_runner_boundary``,
    ``validate_slab_layer_policy``, ``max_pair_bond_threshold``,
    ``_closest_atom_pair``, ``unwrap_connected_pbc``, ``iter_budgeted_candidates``,
    ``evaluate_analytical_hessian``, ``atoms_has_periodic_cell``,
    ``perpendicular_unit``, ``min_close_contact_distance``,
    ``clear_oom_traceback``, ``cleanup_analytical_hessian``,
    ``clear_non_finite_energy_tags``, ``merge_fixatoms``, ``is_penalty_energy``,
    ``resolve_ts_neb_knobs``, ``build_validated_neb_band_from_cfg``,
    ``neb_stage1_schedule``, ``_select_layer_indices``,
    ``_inplane_lattice_shifts``, ``_intact_nonperiodic_components_and_adjacency``,
    ``_unwrap_torchsim_base_model`` / ``_classify_torchsim_model``,
    ``CAMPAIGN_RECOVERABLE_ERRORS`` / ``_resolve_campaign_compositions``, and
    ``_validate_and_merge_cluster_adsorbate_config``); removed dead
    ``SCGODatabaseManager.load_previous_results``, legacy pre-3.28 ASE N+1
    ``_iter_via_get_atoms`` streaming fallback, ``extract_cluster_core``, and
    legacy tuple fallback in ``decode_point_group_subgroups``.
  - Hardened ``benchmark/benchmark_Pt.py`` and
    ``benchmark/benchmark_Pt_surface_graphite.py`` for standalone invocation,
    aligned ``benchmark_common.get_benchmark_params`` MACE budgets with UMA/UPET
    (``niter=10``, ``population_size=50``, ``niter_local_relaxation=200``),
    added ``system_type`` / ``surface_config`` forwarding, removed the hardcoded
    ``batch_size=4`` throttle in ``benchmark_Pt_surface_graphite.py`` in favor
    of TorchSim autobatching (``--batch-size``, default ``None``), and updated
    validation, database, metadata, output-layout, and benchmark docs.
- Bumped minimum ``libmolsymm`` dependency to ``>=3.3.0`` and hardened
  ``symmetrize_cluster_core`` tolerance escalation to validate full group order
  and strict post-projection containment across each ladder rung.

### Fixed

- **Geometry, comparators & diversity (`utils/`, `system_types/`)**:
  - Rejected ``numpy.bool_`` in ``as_int_like``, guarded
    ``EnergyAndStructureComparator.looks_like`` against ``NaN`` / non-finite
    energies, rejected non-finite or negative ``energy_tolerance`` in
    ``EnergyAndStructureComparator``, propagated ``NaN`` through
    ``PureInteratomicDistanceComparator`` ``max_diff``, rejected non-finite
    positions in ``fails_fast_geometric_prefilter``, rejected non-finite
    energies in ``perform_local_relaxation`` (assigning penalty energy), and
    fixed ``dense_mst_from_weights`` on disconnected ``n > 40`` graphs to
    return ``inf``/``nan`` with no self-loops.
  - Isolated caller ``Atoms`` mutations via ``copy_atoms`` and ignored
    non-finite reference distances in vectorized ``DiversityScorer.score()``;
    isolated caller list mutations and accepted ``numpy.int64`` counts in
    ``AdsorbateDefinition``.
  - Fixed scalar ``pbc`` broadcasting in ``in_plane_mic_distance_sq`` and
    ``pbc_neighbour_ranges``, and computed periodic-sub-basis altitudes from
    ``cell[pbc_axes]`` so tilted non-periodic vacuum vectors no longer distort
    neighbour search ranges.
  - Enforced steric clash validation on bare ``system_type="surface"`` when
    ``n_slab_deposit`` is ``None``; split ``system_type="surface_adsorbate"``
    validation with mobile top slab layers (including ``n_slab_deposit=None``)
    into two physical stages (mobile slab against frozen prefix + adsorbate
    against full slab including the relaxed top layer with species-aware
    Alvarez vdW stacking and propagated ``layer_cluster_threshold_ang``),
    fixing detached top-slab acceptance, false rejection of physisorbed
    adsorbates on vdW-layered slabs, and sub-top-layer adsorbate penetration;
    aligned ``FragmentRepositionMutation`` on slab-as-target systems to use the
    same vdW stacking cutoff.
  - Made low-effort GA/TS presets physically honest:
    ``get_low_effort_ts_search_params`` now preserves production
    ``neb_steps="auto"`` / ``torchsim_max_steps="auto"`` (removing the flat
    1000-step ``low_effort_neb_steps`` floor, with the bare-gas
    ``resolve_neb_band_params`` floor raised to ``800`` steps so climbing gas
    NEBs converge cleanly) and caps ``max_pairs`` (default ``6``), while
    ``_apply_low_effort_ga_budget`` explicitly sets
    ``SURFACE_GA_MIN_LOCAL_RELAX_STEPS`` (400) for surface system types instead
    of relying on a hidden runtime clamp.
  - Removed blanket ``connectivity_factor=1.8`` overrides, legacy
    ``neb_steps=2000`` / ``MAX_PAIRS`` patches, and stale documentation from
    ``examples/`` and ``examples/README.md``, removed the UMA-specific
    ``connectivity_factor=1.9`` workaround and ``require_ts_success=False``
    opt-outs from ``tests/integration/test_gpu_examples_integration.py``, and
    tightened end-to-end chemistry/physics assertions (strict saddle endpoint
    ordering ``E_TS > max(E_R, E_P)``, verified first-order saddles, full-minima
    structural validation, frozen-slab immobility, and frozen-adsorbate bond
    preservation).
  - Avoided silently suppressing ``SCGOValidationError`` in
    ``DiversityScorer._score_pairwise`` and ``auto_niter_local_relaxation``,
    and ``SCGOConfigurationError`` in ``_try_analytical_hessian``; re-raised
    CUDA OOM errors across all ``is_true_minimum`` exception paths; set
    ``relax_converged=False`` in ``_assign_penalty_energy``, scoped surface
    post-relax warnings to mobile atoms, prevented ``center_after_relax`` from
    shifting surface slabs, and clamped negative ``stagnation_prob_scale`` to
    ``0.0``.
  - Fixed ``filter_unique_minima`` to infer ``eff_n_mob`` from prebuilt
    comparators and raise ``SCGOValidationError`` on invalid bounds; fixed
    ``initialize_ts_params`` partial ``calculator_kwargs`` merging and targeted
    TS mode overwriting explicit ``None`` on nullable pair gates.
- **Database & metadata (`database/`, `metadata/`)**:
  - Bound ephemeral ``ase_db.connection`` handles for the duration of
    ``database_transaction`` so inner ``da.c.update(...)`` calls and nested
    ``database_transaction`` savepoints reuse the same SQLite handle without
    self-deadlocking and roll back cleanly; switched ``retry_transaction``
    default ``isolation_level`` to ``"IMMEDIATE"``.
  - Preserved SQLite PRAGMA settings across ephemeral ASE DB connections;
    encoded/decoded ``j:`` tag values consistently in SQL filters and updates;
    rejected non-finite float/JSON values in ``_encode_tag_value``; aligned
    read-only stamp timeout with ``DEFAULT_SQLITE_TIMEOUT_S``; rejected
    ``scgo_metadata`` tables missing ``schema_version`` in ``is_scgo_db``.
  - Fixed ``load_reference_structures`` breaking early when ``raw_score IS NULL``
    rows precede scored rows; keyed ``_filter_by_composition``
    run-record cache by actual ``run_*`` ancestor directory; deduplicated
    ``explicit_db_files`` by resolved path, skipped unrelaxed-only ``final_id``
    rows, and deleted stale ``final_rank``/``final_written`` when passed
    ``None`` in ``mark_final_minima_in_db``.
- **Calculators & TorchSim (`calculators/`)**:
  - Raised ``r2scan_d3_hessian`` default finite-difference step to ``2e-3`` Å
    for ``float32`` ``nvalchemiops`` forces, added thread-safe D3 parameter
    caching, and normalized ``default_dtype`` in ``MACE`` helpers.
  - Normalized 0-D scalar and ``(1, 3)`` ``pbc`` tensors via shared
    ``normalize_pbc_tensor`` (fixing UMA batch conversion crashes); fixed
    ``TorchSimFixBondLengths`` multi-system ``fixed_atom_indices``, excluded
    fully-fixed bond pairs from ``get_removed_dof``, guarded permuted batches
    missing local pair indices, replaced raw ``data_ptr()`` MIC cache keys with
    weakref-verified tensor identity, and fixed ``TorchSimPointGroupProjection.to``
    device preservation.
  - Detached grad-tracking tensors and ensured guaranteed
    ``cleanup_analytical_hessian`` execution in ``finalize_analytical_hessian``;
    rejected non-MLIP calculators (such as ``EMT``) in
    ``is_mace_like_calculator`` and ``build_torchsim_relaxer``.
  - Cleared stale ``non_finite_energy`` tags on finite TorchSim and
    ``AseBatchRelaxer`` relaxations, stamped ``relax_converged=False`` on
    non-finite ``AseBatchRelaxer`` outputs, failed closed on attached ASE
    ``PointGroupProjection`` when ``use_pg`` is off, wired custom
    ``runner_kwargs["autobatcher"]`` into OOM backoff/reprobe, rejected
    negative ``max_steps`` in ``relax_neb_bands``, and prevented
    ``AseBatchRelaxer`` from stripping pre-existing caller point-group
    constraints.
- **Surface, cluster-adsorbate, initialization & symmetry (`surface/`, `cluster_adsorbate/`, `initialization/`, `symmetry/`)**:
  - Replaced all-pairs ``FixBondLengths`` with a greedy shortest-first
    full-row-rank independent distance basis in
    ``attach_adsorbate_internal_geometry_constraints`` (one combined
    ``FixBondLengths`` across fragments, prioritizing covalent bonds) so ASE
    SHAKE converges cleanly without singular constraints on linear (``CO2``),
    planar (``H2CO``), and 3D (``CH4``) adsorbates.
  - Preserved 1D PBC in ``validate_slab_pbc``, set explicit
    ``pbc=(True, True, False)`` in ``build_graphite_slab``, normalized
    ``_is_collinear_in_plane``, computed tilted-cell vacuum-gap warnings in
    ``SurfaceSystemConfig`` from perpendicular cell height, and preserved
    non-slab ``FixAtoms`` via shared ``merge_fixatoms``.
  - Fixed ``_ray_cast_drop_interval`` floor/empty-interval handling (admitting
    hollow-site H on Au(111)), exact tangent-sphere ``estimate_core_site_capacity``,
    order-invariant and non-orthogonal concave-edge site height bounds in
    ``_pythagorean_site_height_bounds``, mobile-slab ``surface_adsorbate``
    partition reconciliation in ``partition_metadata``, invalid height-window
    fallback in ``placement.py``, planar hollow sites on primitive periodic slabs,
    MST-based unwrapping of periodic chains wider than ``L/2`` in
    ``unwrap_core_for_hull_sites``, and ``query_r`` truncation in ``sites.py``.
  - Enabled ``FragmentRepositionMutation`` on adsorbate-only fixed-slab
    systems (``core_symbols=[]``); unwrapped PBC-straddling fragments in
    ``_fragment_template_for_tag`` and propagated
    ``allow_cluster_fragmentation`` / ``allow_adsorbate_surface_detachment``
    through ``_FragmentMutation`` and ``create_mutation_operators``.
  - Aligned AU representatives in the world symmetry frame in ``paired_rmsd``
    and ``blend_core_representatives``; fixed ``_solve_clash_free_linear_step``
    returning clashing upper bounds, ``mutate_core_fragment`` homotop orbit
    swaps (preserving ``D2h``/``C2v`` without collapsing atoms), strict ``tol``
    and linear ``Dinfh``/``Cinfv`` projection fallback in
    ``build_point_group_representation``, linear ``Dinfh`` acceptance when
    targeting ``D2h`` in ``symmetrize_cluster_core``, ephemeral parent
    ``.info`` key stripping and ``TAG_POINT_GROUP_BROKEN`` preservation in
    ``_finish_individual``, ``_add_atoms_batch_mode`` species/factor forwarding
    and single-mode fallback, homodimer/homotrimer reuse in ``_try_seed_growth``,
    and 1-at-a-time fallback in ``remove_atoms_from_vertices``.
  - Stripped stale DB tags, constraints, calculators, PBC, and ``confid`` from
    reused seeds via ``_clean_seed_atoms``, and handled non-finite energies
    without crashing in ``deduplicate_seed_candidates``.
- **GA, basin hopping, runners & minima search (`ase_ga_patches/`, `algorithms/`, `minima_search/`, `runner_*.py`, `param_presets.py`)**:
  - Prevented ``BreathingMutation`` and ``FlatteningMutation`` from deforming a
    single rigid ``use_tags=True`` moiety (returning ``None`` instead) and
    skipped registering single-fragment ``flattening_ads`` / ``breathing_ads``
    in ``ga_common.py`` (requiring ``len(ads_tags) >= 2``); fixed
    ``RotationalMutation`` ``movable_mask`` overwriting earlier chosen tags;
    stripped stale diversity/connectivity cache tags on offspring finalization;
    fixed ``FitnessStrategyPopulation.get_two_candidates`` falsely incrementing
    ``_generation_count``; tagged unrelaxed GA DB rows with ``run_id``;
    overwrote stale/missing ``potential_energy``/``raw_score`` in
    ``_write_relaxed_candidate`` even when ``relaxed`` carries other tags;
    switched GA offspring worker pools to ``spawn`` context; re-baselined
    diversity early-stopping ``best_value`` on epoch shifts.
  - Fixed ``bh_go`` reference-less ``freeze_core_geometry`` shifting to use
    MIC-aware closest-atom-pair and updated ``diversity_scorer`` references on
    rejected iterations too; preserved strategy ordering via
    ``sort_minima_by_fitness`` in ``run_trials``; validated GO/TS
    ``cluster_adsorbate_config`` coherence before GO and fixed
    ``run_go_campaign`` ``output_dir`` normalization and explicit
    ``adsorbate_definition`` path keys.
  - Returned ``None`` from ``resolve_max_endpoint_mismatch(..., system_type=None)``,
    rejected ``bool`` ``seed`` values in ``get_ts_search_params``, and left
    preset slot-level ``n_jobs_*`` and ``diversity_*`` unset (``None``) so
    top-level preset overrides inherit cleanly.
- **Transition-state search & NEB (`ts_search/`)**:
  - Fixed ``consistent_product_positions`` to unwrap intact mobile fragments
    along product MIC bonds (preventing 180°-rotated dimer tearing across PBC)
    and preserved opposite-site adsorbate distances during frozen-core
    ``gas_cluster_adsorbate`` ``_overlay_product_core`` alignment.
  - Fixed rigid-fragment Slerp PBC-straddling unwrapping and MIC shortest-path
    COM interpolation in ``_slerp_rigid_fragment_about_com``, remapped
    ``FixBondLengths`` on permuted product endpoints in ``interpolate_path`` /
    ``apply_endpoint_constraints_to_band``, and rotated + species-rematched
    unfixed top-slab atoms during discrete surface symmetry alignment.
  - Stopped ``_image_potential_energy`` from masking ``ValueError`` /
    ``CalculatorSetupError`` behind stale cached energies; raised
    ``SCGOValidationError`` on mismatched ``forces`` length in
    ``constrained_vibrational_spectrum`` and on ``NaN`` positions in
    ``validate_initial_neb_path``; rejected ``NaN`` energies in
    ``symmetry_product_rejected``; caught ``UnknownFileTypeError`` on empty
    ``ts_{pair_id}.xyz`` in ``_load_completed_neb_result_with_meta``; verified
    endpoint provenance and energies in ``resume_completed_pair``.
  - Omitted absent passthrough keys in ``coerce_ts_params_to_runner_kwargs``
    instead of emitting ``None`` overrides, preserved ``neb_steps="auto"``
    through ``NebRunConfig`` so per-pair arc-length step scaling activates in
    serial and parallel NEB, and preferred actual mobile symbols (including
    mobile top-slab atoms) in ``run_transition_state_search``.
  - Stripped inherited ``final_unique_minimum``/``final_id``/``systems_row_id``/
    ``confid`` tags and rejected non-finite ``ts_energy``/``barrier_height`` in
    ``add_ts_to_database``; fixed ``write_final_unique_ts`` to use the
    lowest-energy representative edge consistently; indexed existing canonical
    TS rows under all canonical pair keys in ``_existing_canonical_ts_entries``
    and prevented distinct ``unique_ids`` pairs sharing ``pair_id`` from
    colliding or demoting each other in ``tag_unique_ts_in_databases``.
- **Pre-v1.0.0 deep codebase audit & hardening**:
  - **Calculators, TorchSim & TS search (`calculators/`, `ts_search/`)**:
    Forwarded local pair/fixed-atom metadata in
    ``TorchSimFixBondLengths.select_sub_constraint`` (fixing split/concat/permute
    autobatcher crashes when ``FixAtoms`` and ``FixBondLengths`` coexist) and
    fast-pathed uniform-cell ``_complete_cell``; guarded
    ``wrap_model_with_r2scan_d3`` against double-wrapping ``SumModel`` and
    shared ``add_r2scan_d3_hessian``; clamped ``steps_between_swaps`` in
    ``TorchSimBatchRelaxer._relax_batch_once`` so non-multiple-of-5 step budgets
    are not silently truncated; relaxed ``_single_point_batch`` constraint
    handling; guarded ``state.cell is None`` in ``upet_helpers``; deferred
    ``mace_mp`` import out of module import time; wired ``find_transition_state``
    with ``use_torchsim=True`` through ``build_torchsim_relaxer(calculator, ...)``;
    preserved 3D periodic z-axis MIC in ``neb_interpolation``; pruned stale
    ``final_unique_ts_summary.json`` on zero candidates; cleared stale forces in
    ``align_and_polish_frozen_core_pair``; narrowed analytical-Hessian FD
    fallback to ``NotImplementedError``/CUDA OOM; cached ``ads_fp_j``, hoisted
    NEB clash pair plans, and unified band-param/prescreening helpers.
  - **Surface, cluster-adsorbate, initialization & symmetry (`surface/`, `cluster_adsorbate/`, `initialization/`, `symmetry/`)**:
    Subtracted the ``1.0`` baseline via excess weights in
    ``_pick_defect_focal_point`` (fixing N-doped graphite ``defect_bias_probability``),
    threaded caller ``blmin`` into ``_ray_cast_drop_interval``, eliminated
    ephemeral-core ``_SLAB_CLASH_CHECKER_CACHE`` pollution, precomputed
    defect-biased site pools, validated ``SurfaceSystemConfig.init_mode``,
    unwrapped PBC coordinates in ``_is_collinear_in_plane``, and capped
    ``_exposed_surface_atom_indices`` depth for layered/honeycomb slabs;
    propagated ``connectivity_factor`` through
    ``_FragmentMutation._placement_config``, aligned linear central-anchor
    fragments (``CO2``/``CS2``/``N2O``) side-on in
    ``infer_fragment_outward_vector``, fixed fixed-prefix slab constraints in
    ``prepare_atoms_for_local_relax``, lazily evaluated spin poses, and
    encapsulated ``_PlanarPeriodicSetup`` dispatch; unblocked sampled Wyckoff
    symmetry templates (``Pt12Au12`` ``D2h``, monatomic ``Kh``) with consistent
    symmetry tagging, fixed ``zs_b`` copy-paste in ``pair_selection``, forwarded
    ``connectivity_factor`` in ``SymmetryOperatorMutation``, walked nested
    pairing operators via BFS in ``stamp_pairing_symmetry``, allowed 1-atom
    ``Kh`` cores in ``PointGroupProjection``, shuffled ``_growth_order_random``,
    widened narrow-window guards in ``_pack_spherical_soft_spheres``, retried
    linear shrink attempts and exact seed candidates, and consolidated
    ``templates.py`` into a single ``_TemplateSpec`` table.
  - **Algorithms, GA patches, database, runners & utils (`algorithms/`, `ase_ga_patches/`, `database/`, `metadata/`, `system_types/`, `minima_search/`, `runner_*.py`, `utils/`)**:
    Fixed ``_analytical_axis_clearance_shift`` interval sweep for non-clashing
    ``axial < 0`` pairs, validated ``split_slab_and_mobile`` bounds, avoided
    duplicate unshifted mirror evaluations, fixed 3-atom trimer splits and
    linear-moiety ``moved_past_identity`` guards in ``RotationalMutation``,
    stretched short steps in ``RattleMutation.mutate_few_atom_kick``, used
    ``resolve_active_point_group`` consistently across GA/BH/simple/mutation
    weights (fixing ``"C1"``), propagated ``surface_normal_axis`` in BH and slab
    start generators, passed ``apply_constraint=False`` in
    ``_write_relaxed_candidate``, cleared unstarted batches on
    ``GpuRelaxWorker.shutdown()``, and skipped half of symmetric periodic shifts
    in ``_slab_clash``; preserved ``go_params`` MACE ``dispersion_xc`` across
    partial ``ts_params`` and ``calculator_kwargs=None``, inherited
    ``freeze_core_geometry=None`` in coherence validation, rejected dummy ``'X'``
    atoms and identical-element/colliding campaign keys, included
    ``neb_tangent_method`` in ``NebRunConfig.from_resolved_knobs``, preserved
    explicit ``None`` targeted pair gates, delegated ``resolve_physical_mic`` to
    ``atoms_has_periodic_cell``, fixed ``energy_tolerance=0.0`` binning, gated
    ``SCGODatabaseManager`` fingerprinting behind ``enable_caching``, avoided
    unnecessary constraint deepcopies in ``compute_final_id`` and write locks in
    ``mark_final_minima_in_db``, removed dead ``persist`` write-back and
    zero-caller helpers (``symmetry_product_rejected``,
    ``core_adsorbate_partition_counts``, ``adsorption_height_max`` on
    ``resolve_slab_stacking_cutoff``), and consolidated/tightened the test suite.
  - **Calculators & TorchSim (`calculators/`, `utils/fitness_strategies.py`)**:
    Fixed mixed-batch ``FixAtoms`` + ``FixBondLengths`` slicing crash in
    ``TorchSimFixBondLengths.select_constraint``; prevented ``relax_batch(..., steps=0)``
    from mutating coordinates under ``target_point_group``; checked NEB energy
    and position finiteness in Stage 1 and output unpacking; cleared tensors
    before GPU OOM cleanup in ``r2scan_d3_hessian``; deep-copied ``"data"`` in
    ``_reattach_input_metadata``; guarded ``FitnessStrategy.DIVERSITY`` against
    rescuing ``PENALTY_ENERGY`` or non-finite energies; tightened
    ``get_run_id_from_dir`` regex matching.
  - **Surface & cluster-adsorbate (`surface/`, `cluster_adsorbate/`, `system_types/`)**:
    Unified stepped-surface exposed top-layer detection
    (``slab_exposed_top_layer_indices``) across deposition, binding validation,
    and ``FragmentRepositionMutation`` (fixing 2-layer slab/graphite target
    slicing); unwrapped PBC-straddling cores before hull site enumeration;
    propagated ``layer_cluster_threshold_ang`` in
    ``prepare_slab_search_surface_config`` and ``resolve_uniqueness_geometry``;
    used tilted-cell 3D MIC clash checks; filtered unreachable hollow sites in
    ``_pythagorean_site_height_bounds``; validated ``n_slab >= 0`` in
    ``attach_core_fixatoms`` and rejected conflicting ``fix_all_slab_atoms`` +
    layer counts; recorded multi-fragment ``batch_site_counts`` in
    ``build_hierarchical_core_fragment_cluster``; accepted ``tuple`` in
    ``normalize_adsorbates_input``.
  - **GA patches, initialization & symmetry (`ase_ga_patches/`, `initialization/`, `symmetry/`)**:
    Isolated ``movable_mask`` across ``_reanchor_positions_to_slab``,
    ``seat_positions_onto_slab``, ``RotationalMutation``, and
    ``CutAndSplicePairing._try_seam_projection``; keyed cut-and-splice
    sheet/adsorbate matching by ``(symbol, is_tag_zero)`` to prevent shared-element
    ``KeyError``; removed buggy ``min_fractional_span`` threshold in tag gather;
    fixed ``FlatteningMutation._resolve_normal_offsets`` staircase drift and
    ``InPlaneRotateMutation`` ``min_angle`` ordering; scaled
    ``FitnessStrategyPopulation.__get_fitness__`` subsets against full-population
    quantiles; enforced validation/reordering on empty-delta ``grow_from_seed``
    and steric floor in ``_try_exact_match``; wired order-independent alloy
    template shrinking; respected caller ``clash_factor`` in Wyckoff packing and
    orthonormalized skewed free-axis bases in ``fragment_moves``.
  - **Algorithms & minima search (`algorithms/`, `minima_search/`)**:
    Stripped stale parent DB/score tags from unary GA offspring and BH trials
    (``strip_parent_db_tags``); updated stagnation counters even when
    ``early_stopping_niter == 0``; fixed multimetallic ``surface_adsorbate``
    crossover detection in ``create_ga_pairing``; prevented exact-symmetry GA
    stalls on single-member or incompatible-AU populations; forwarded
    ``surface_normal_axis`` into ``SurfaceSlabStartGenerator``; fixed
    ``bh_go`` mixed core/adsorbate rigid-group moves, gas ``reference_core``
    translation, ``adsorbate_fragment_template`` forwarding, and auto-budget
    mobile composition resolution; stripped timing kwargs for ``simple`` GO and
    passed ``n_slab`` into ``apply_primary_cell_shift`` during export.
  - **TS search, runners & presets (`ts_search/`, `utils/ts_runner_kwargs.py`, `runner_*.py`, `param_presets.py`)**:
    Added ``_ConstrainedNEB`` to project ASE NEB spring/climbing forces through
    holonomic ``FixBondLengths`` constraints; fixed ``coerce_ts_params_to_runner_kwargs``
    dropping MACE ``model_name`` / ``model_kind``; stopped
    ``run_transition_state_search`` from clobbering FairChem/UMA ``float64``
    with ``float32``; used ``_UNSET`` sentinels so explicit ``None`` disables
    pair-selection and mismatch gates; forwarded ``layer_cluster_threshold_ang``
    into ``prepare_slab_search_surface_config``; ran surface TS geometry gating
    before writing ``timing.json``; marked unusable parallel NEB bands
    ``status="failed"``; rejected explicit ``{"system_type": None}`` in
    ``_reject_system_keys``; aligned per-composition recoverable error isolation
    across ``run_go_campaign``, ``run_go_ts_campaign``, and ``run_ts_campaign``.
- **Pre-v1.0.0 audit fixes & consolidations (P1–P3)**:
  - **Strict first-order saddle verification & TS validation (`ts_search/`, `param_presets.py`, `ts_runner_kwargs.py`)**:
    Wired ``require_first_order_saddle`` and ``hessian_max_mobile`` (default
    ``12``, or ``None`` for unlimited FD) into ``TS_POSTPROCESS_DEFAULTS``,
    ``NebRunConfig``, and ``run_ts_search``; ``_finalize_neb_result`` now records
    ``saddle_verified`` and rejects unverified candidates when an evaluator is
    present under ``require_first_order_saddle=True``; fixed ``_hessian_fn``
    coercing ``None`` into ``array(nan)``; enforced endpoint stoichiometry and
    atomic-number ordering in ``find_transition_state`` / ``interpolate_path``;
    checked ``relax_neb_bands`` output alignment and ``None`` outputs;
    consolidated ``UnexpectedPairErrorTracker`` to count only attempted pairs
    (excluding resumed/skipped pairs); coerced dict ``adsorbate_definition`` and
    wrapped ``shared_relaxer`` teardown in ``try/finally``.
  - **Tag-bag isolation (`utils/combine_atoms.py`, `surface/`, `cluster_adsorbate/`, `algorithms/`)**:
    Consolidated ``copy_atoms`` / ``detach_atoms_info`` in
    ``scgo.utils.combine_atoms`` detaching both ``info["key_value_pairs"]`` and
    ``info["data"]`` across ``concatenate_inherit_cell_pbc``,
    ``create_deposited_cluster_batch`` (replacing ``[core] * n``),
    ``hierarchical.py``, ``ga_common.py``, ``basinhopping_go.py``, and
    ``geneticalgorithm_go_torchsim.py``.
  - **SQLite commit durability, retry safety, stoichiometry & metadata indexing (`database/`, `metadata/`, `minima_search/`)**:
    Patched ASE ``SQLite3Database.__exit__`` to always close and clear
    ``self.connection`` on failure so ``database_retry`` re-entry never raises
    ``AssertionError``; retried ``conn.commit()`` inside
    ``close_data_connection`` and propagated exhausted commit failures instead
    of rolling back silently (updating ``ga_go``/``bh_go``/``simple_go`` and
    ``SCGODataConnection.__exit__``); passed full-system stoichiometry to DB
    queries in ``bh_go``, ``ga_go``, and ``minima_search/core.py`` (preventing
    surface/adsorbate DBs from being discarded) while consolidating
    ``probe_db_stoichiometry``; cleared superseded ``final_unique_minimum`` DB
    tags in ``mark_final_minima_in_db`` and replaced unused ``idx_energy`` with
    ``idx_systems_final_id_json`` plus batched ``IN (...)`` lookups; validated
    ``scgo_metadata.schema_version`` in ``is_scgo_db``; isolated parallel
    Hessian ``calculator.directory`` per worker and wrote
    ``results_summary.json`` only after XYZ export succeeds.
  - **Calculators & TorchSim (`calculators/`, `utils/mlip_extras.py`)**:
    Hardened ``ensure_fairchem_torchsim_pbc_compat`` with a real mixed-PBC
    ``SimState`` probe and fail-open version fallback (consolidated via
    ``package_version_at_least``); scoped TorchSim max-steps warning suppression
    to ``_call_torchsim_quiet`` (supporting both 0.6.x and 0.7.0 wording) and
    recorded per-system ``final_fmax``, ``relax_converged``, and
    ``relaxation_steps`` across FIRE/GD/BFGS/LBFGS (fixing multi-system
    BFGS/LBFGS ``.item()`` crashes) and ASE relaxers; unified
    ``max_steps=None`` / ``< 0`` validation across ``TorchSimBatchRelaxer`` and
    ``AseBatchRelaxer``; verified CUDA/MPS availability in
    ``resolve_torch_device``; replaced ``get_ident()`` dict in
    ``torch_load_weights_only_false`` with ``threading.local()`` + closure;
    propagated ``_offsets_stale`` in ``TorchSimPointGroupProjection`` and
    hoisted periodic MIC matrix inversions out of the SHAKE loop.
  - **Algorithms, symmetry, initialization & surface (`algorithms/`, `symmetry/`, `initialization/`, `surface/`, `system_types/`, `cluster_adsorbate/`)**:
    Used ``AdsorbateDefinition.effective_fragment_lengths`` in
    ``_require_fragment_lengths`` / ``resolve_neb_mobile_dims`` and rejected
    non-positive lengths in ``apply_mobile_core_ads_tags``; kept the full
    mutation operator pool under ``use_adaptive_mutations=False`` (removing
    redundant static weight branching); validated ``n_top >= 0`` and fixed
    ``n_top=0`` slicing in ``deduplicate_minima``; normalized ``target_point_group``
    in ``_run_random_spherical_strategy`` / ``random_spherical`` / ``bh_go`` /
    ``simple_go``; copied cached hull normals and marked ``ClusterExtent``
    arrays read-only; validated Schoenflies labels in
    ``require_point_group_label`` and replaced ``round(trace, 3)`` bucketing
    with ``tol``-aware axis matching in ``seed_symmetry.py``; validated element
    symbols in ``normalize_connectivity_factor``; used Cartesian in-plane
    distance in ``_central_atom_index``, threaded ``surface_normal_axis`` into
    ``_classify_graphite_top_sublattice``, and set ``expand_cubic_cell_to_fit``
    to ``span + 2 * margin`` per-side clearance; measured true wall-clock
    overlap in ``ga_cpu_gpu_pipeline.py``.
  - **Test suite isolation & CI contracts (`tests/`, `.github/workflows/`)**:
    Added autouse per-test cwd isolation and logging/warnings restoration in
    ``tests/conftest.py``, switched ``requires_multicore`` to
    ``os.sched_getaffinity``, enabled ``--dist loadgroup``, ``not benchmark``
    in ``fast_marker``, and ``SCGO_FULL_INIT_MATRIX=1`` on full/nightly CI,
    enforced ``not benchmark`` on custom GPU markers, added ``uma`` to
    ``modal-gpu.yml`` suite options, tightened vacuous/leaky tests, and avoided
    eager weight downloads in fast CPU suites.
- **Pre-v1.0.0 deep audit, bug fixes, fallback removals & complexity reduction**:
  - **Calculators & TorchSim (`calculators/`)**: Isolated non-finite positions
    and forces per bond in ``TorchSimFixBondLengths`` (preventing batch-wide
    SHAKE/RATTLE projection zeroing), generalized ``finalize_analytical_hessian``
    to average 4D MACE committee Hessians, replaced invalid ``dt_min`` with
    ``alpha_start``/``fire_flavor`` in TorchSim FIRE NEB, disabled MPS for
    UMA/UPET in ``TorchSimBatchRelaxer``, cached ``_BorrowedFairChemModel``
    subclasses and evicted UMA Hessian caches in ``reset()``, wrapped
    ``r2scan_d3_hessian`` cleanup in ``try/finally``, hardened
    ``normalize_pbc_tensor`` / ``_complete_cell`` / ``collect_ase_fixbondlengths``
    / ``AseBatchRelaxer``, removed 8 circular ``TorchSimBatchRelaxer``
    passthrough wrappers and 1-line ``infer_*`` wrappers, and dropped dead
    ``uma_helpers`` fallbacks.
  - **TS search & NEB (`ts_search/`, `pair_selection_defaults.py`)**: Forwarded
    reference endpoint energies on CPU geometry backfill so symmetry-copy and
    endpoint-drift vetoes remain active, prevented ``_image_has_cached_forces``
    from triggering live ASE force evaluations, fixed nested SQLite
    ``database_retry`` inside ``_persist_canonical_ts_entry`` transactions,
    failed closed on missing ``freeze_core_geometry`` in checkpoints and
    guarded corrupt scalar metadata, unwrapped PBC-straddling fragments in
    ``_match_adsorbate_fragments_by_com``, guarded planar/collinear >=5-atom
    scaffolds in ``_minimally_rigid_scaffold_edges``, pruned stale
    ``final_unique_ts/*.xyz`` on 0-TS reruns, fixed parallel NEB per-pair
    timing division, dropped pre-v1.0.0 legacy checkpoint fallbacks and 12 dead
    exception re-raise clauses, and unified post-NEB finalization and geometry
    screening across serial and parallel backends.
  - **Surface, cluster-adsorbate & system types (`surface/`, `cluster_adsorbate/`, `system_types/`)**:
    Fixed single rigid triple-bonded fragment (``N2``/``CO``) intra-fragment
    self-clash masking in deposition, aligned empty-core multi-fragment
    validation across ``surface_cluster_adsorbate`` and gas phase, unioned
    mobile and 2-layer registry support indices in ``dedup_geometry`` so
    1-layer relaxed slabs preserve fcc/hcp and Bernal α/β site distinction,
    fixed multi-step supercell exposed top-layer detection in
    ``slab_exposed_top_layer_indices``, passed full slabs to
    ``resolve_slab_stacking_cutoff`` in ``FragmentRepositionMutation``,
    protected cached surface-site arrays, inherited periodic cell/pbc from
    ``clash_atoms`` in ``place_fragment_on_cluster``, unified core-seeded batch
    execution and deposit validation policy (breaking the ``surface.validation``
    ↔ ``system_types.validation`` cycle), and deduplicated fragment-anchor
    validators.
  - **Initialization & symmetry (`initialization/`, `symmetry/`)**: Enforced
    GA ``blmin`` steric floor in ``_try_strategies_in_order``, excluded failed
    ``template_index`` from fallback redraws, fixed total clash count reporting
    in ``get_structure_diagnostics``, fixed ``total_target`` off-by-one and
    empty-target seed cleaning in ``random_spherical.py``, fixed fractional
    rounding overflow in ``_apportion_bounded_targets``, added ``cuboctahedron``
    size guards, registered ``atexit`` cache cleanup for ``_cotton_group_data``,
    made ``_same_centered_seed`` rotation/permutation-invariant, allowed
    exact-size centered seeds in ``combine_seeds_symmetric``, passed
    ``blmin_ratio=None`` on ``C1`` assembly, fixed linear-step right-boundary
    epsilon, guarded origin atoms in ``dinfh_inversion_pairs``, used polar
    ``center_a`` in representative projection, unified isotropic rescaling via
    ``feasible_isotropic_scale``, and removed the legacy ``SubgroupAssembly``
    mono-metal polyhedron fallback and redundant validation/hashing passes.
  - **Algorithms, GA patches, database, metadata, runners, presets & utils**:
    Fixed ``_post_process_ga_mutant`` discarding ``_CONNECTIVITY_CHECKED_KEY``,
    inverted ``check_connectivity_proj`` in ``BreathingMutation`` /
    ``_rescue_best_candidate``, ``bh_go`` constraint JSON persistence /
    frozen-core adsorbate dragging / post-relax ``_shrink_dr()``,
    ``PermutationMutation`` ``blmin=None`` early abort, ``unrelaxed_drained``
    clobbering, ``run_go_ts`` top-level key & ``optimizer_params`` validation,
    MatPES ``dispersion_xc`` leakage on non-MatPES MACE models in
    ``get_ts_search_params``, ``connectivity_factor`` inheritance in
    ``_run_go_ts_pipeline``, ``mark_final_minima_in_db`` empty/missing
    ``db_paths`` handling, symlinked ``base_dir`` resolution in
    ``resolve_run_id_from_db_path``, XYZ ``run_id`` backfill ordering, registry
    filename matching in ``discover_db_files``, ``canonicalize_relaxed_for_storage``
    with ``surface_mode=True, n_slab=0``, ``filter_unique_minima`` with untagged
    ``EnergyAndStructureComparator``, ``validate_composition`` rejecting dummy
    ``"X"``, ``initialize_params({"calculator_kwargs": None})``, and CUDA
    device-index / broken-torch guards; dropped legacy DB v1 schema range, 5
    legacy ``DROP INDEX`` DDLs, dead shims/wrappers, and consolidated campaign
    loops, surface resolution, budget helpers, cache composition, and
    duplicate/vacuous tests across the suite.
- **Pre-v1.0.0 complexity reduction, module consolidation & deep audit fixes**:
  - **Module consolidation & deduplication (`utils/`, `database/`, `surface/`, `cluster_adsorbate/`, `algorithms/`, `ase_ga_patches/`, `ts_search/`)**:
    Consolidated ``BoundedLRUCache``, ``UnifiedCache``, and ``get_global_cache``
    into ``scgo.utils.cache`` (removing ``scgo/database/cache.py``,
    ``scgo/database/exceptions.py``, ``scgo/utils/messages.py``,
    ``scgo/utils/path_keys.py``, ``scgo/surface/composition.py``,
    ``scgo/surface/objectives.py``, ``scgo/surface/pbc.py``,
    ``scgo/cluster_adsorbate/combine.py``, ``scgo/algorithms/result_collection.py``,
    ``scgo/algorithms/run_context.py``, ``scgo/ase_ga_patches/_tag_gather.py``,
    ``scgo/ase_ga_patches/mutations/_finalize.py``, and
    ``scgo/ts_search/ts_statistics.py``); converted ``scgo.database`` to lazy
    exports; eliminated duplicated connectivity/Hungarian/tangent/fingerprint
    code paths and single-caller constant sprawl.
  - **Core utils, metadata, runners & presets (`utils/`, `database/`, `metadata/`, `system_types/`, `param_presets.py`, `runner_*.py`, `minima_search/`)**:
    Fixed ``_prim_mst_py_rows`` NaN edge handling (``n <= 40``),
    ``filter_unique_minima`` with ``EnergyAndStructureComparator``, nested NumPy
    scalar tag coercion, ``base_dir == run_*`` path handling, SQL
    ``json_extract`` projection in ``mark_final_minima_in_db``, and CUDA OOM
    propagation in parallel Hessian validation and DB helpers; defaulted preset
    ``connectivity_factor`` to ``None`` so 4-tier resolution works as
    documented; fixed partial ``calculator_kwargs`` merging, targeted TS
    ``pair_score_w_*`` unit ordering, ``fragment_anchor_index``/``fragment_bond_axis``
    preservation when ``adsorbates=`` is passed, slot-level
    ``freeze_core_geometry`` coherence, and dict ``adsorbate_definition``
    coercion in final structural gating.
  - **Surface, cluster-adsorbate, initialization & symmetry (`surface/`, `cluster_adsorbate/`, `initialization/`, `symmetry/`)**:
    Fixed adsorbate-only physisorption height ceilings
    (``max_contact_distance_a``), intra-fragment ``skip_mask`` on multi-fragment
    self-clash checks, stepped-surface local ``z_min_floor`` height bounds,
    planar ``N >= 4`` Delaunay sites, ``layer_cluster_threshold_ang`` forwarding
    in reposition/detach mutations, and ``fixed_core`` batch retries; fixed
    polar 1-DOF sign preservation in ``representatives.py``, ``clash_factor``
    enforcement in Wyckoff packing, coset replication with
    ``target_composition=None``, ``SymmetricCoreMutation.get_new_individual``
    geometry gating, content-keyed AU/RMSD caches, 1D-rod decahedron templates,
    and centrosymmetric duplicate ``[A, A]`` seed avoidance.
  - **Algorithms, GA patches, calculators & TS/NEB (`algorithms/`, `ase_ga_patches/`, `calculators/`, `ts_search/`)**:
    Gated ``PENALTY_ENERGY`` and non-finite positions across ``bh_go``,
    ``ga_go``, and ``simple_go``; fixed ``bh_go`` slab-search ``n_slab``
    normalization, input-copy isolation, tag-0 rigid-group splitting, and
    frozen-core gas projector ``check_connectivity=False``; fixed
    ``CutAndSplicePairing`` frozen-core frame rotation, ``BreathingMutation``
    ``scale_max`` cap, ``in_plane_slide`` displacement cap, and strict
    ``run_id`` batch isolation; fixed ``TorchSimPointGroupProjection``
    ``_local_offsets`` on ``reindex``/``to``, ``TorchSimFixBondLengths``
    ``fixed_atom_indices`` in ``select_constraint``, ``r2scan_d3_hessian`` tail
    OOM backoff, ``InnerDelegatingCalculator`` post-reset ``all_changes``,
    ``uma_helpers`` ``bincount`` minlength, and reduced PCG/NEB GPU→CPU syncs;
    forwarded ``binding_penetration_tolerance_a`` to NEB endpoints, union-find
    merged rigid ``mob_tags`` with $3n-6$ IDPP scaffolds, grouped parallel NEB
    step budgets, canonicalized reversed ``pair_id``, skipped IDPP screening
    when all pairs resume, and failed closed on stale image calculators and
    corrupt resumed endpoints; tightened CI GPU marker intersections and test
    assertions.
- **Pre-v1.0.0 final audit, bug fixes, hot-path speedups & complexity reduction**:
  - **Core utils, database & metadata (`constants.py`, `exceptions.py`, `utils/`, `database/`, `metadata/`)**:
    Propagated CUDA OOM (and avoided returning stale forces) in
    ``ensure_float64_forces`` and ``extract_energy_from_atoms``; caught
    ``SCGOValidationError``/``IndexError`` in ``DiversityScorer._score_pairwise``
    and guarded out-of-bounds candidates; validated ``index_start``/``index_stop``
    at ``PureInteratomicDistanceComparator.__init__`` and ``max_size`` in
    ``UnifiedCache``; honored positive-weight ``blocks`` in
    ``filter_unique_minima``; fixed ``atomic_write_xyz`` read-write ``fsync``
    and ``get_adaptive_mutation_config`` ``prob_floor`` clamp; short-circuited
    negative metadata matches in ``_filter_by_composition`` and memoized
    process-wide SQLite JSON1 checks; removed unused ``DEFAULT_ENERGY_TOLERANCE``,
    ``SCGONotImplementedError``, ``package_version``, dead fallbacks, and
    redundant re-exports.
  - **Surface, cluster-adsorbate & system types (`surface/`, `cluster_adsorbate/`, `system_types/`)**:
    Allowed intra-layer mobile-slab fragmentation on open/stepped crystal slabs
    (e.g. ``fcc(110)``) during ``surface``/``surface_adsorbate`` validation while
    still rejecting detached top layers; forwarded
    ``ClusterAdsorbateConfig.structure_min_distance_factor`` to surface deposit
    validation; fixed ``validate_adsorbate_definition`` mismatched
    ``core_symbols`` and ``surface_adsorbate`` guards and enforced strict types
    in ``AdsorbateDefinition.__post_init__``; aligned ``_core_to_analysis_frame``
    via ``fit_world_frame``; cached ``layer_stacking_cutoff_from_template``,
    reduced flat-slab ``slab_exposed_top_layer_indices`` geometry work, and
    forwarded ``n_jobs`` in ``build_hierarchical_core_fragment_cluster_batch``;
    removed dead ``radii_derived_height_bounds`` and redundant ``SystemPolicy``
    properties.
  - **Initialization & symmetry (`initialization/`, `symmetry/`)**:
    Fixed ``mutate_core_operators`` at loose ``symmetry_tol`` (e.g. ``0.1`` Å),
    anchored ``_solve_reconstructed_rep_step`` on reconstructed symmetric
    coordinates, made ``symmetrize_or_tag_core`` non-mutating for ``C1``/``None``,
    forwarded ``blmin_ratio=None`` in ``symmetry:<PG>`` templates, preserved
    contiguous species runs in ``_add_atoms_batch_mode``, and guarded
    ``n_atoms <= 2`` in ``_run_template_strategy``; replaced O(N² log N)
    template rotation hashing with O(1) ``random_rotation_matrix``, moved
    ``KDTree`` into convex-hull batch placement, vectorized
    ``dinfh_inversion_pairs``, skipped discarded exact-candidate postprocessing
    when ``include_exact=False``, and removed dead helpers
    (``geometry_helpers.pairwise_distances``, ``_assign_exact_composition``,
    ``analyze_disconnection``, ``_is_valid_placement``, ``_is_exact_template_size``,
    ``cluster_passes_ga_blmin``).
  - **Calculators & TorchSim (`calculators/`, `utils/{cuda,mlip_extras,torchsim_policy}.py`)**:
    Blocked single-system UMA ``"turbo"`` / ``inner.inference_settings`` reuse in
    batched TorchSim; checked device alongside dtype in
    ``ensure_torchsim_mace_wrapper``; released calibration GPU ``SimState``
    tensors before ``mem_get_info`` and ``release_gpu_memory``; allowed upward
    ``VramBatcherState`` re-calibration on smaller NEB batches; rejected ``bool``
    in ``as_torch_device`` and skipped CUDA sync on explicit ``"cpu"``/``"mps"``;
    hoisted loop-invariant SHAKE masks, eliminated redundant GPU→CPU syncs in
    SHAKE/RATTLE and FairChem batching, vectorized ``select_sub_constraint``
    with ``torch.searchsorted``, and added a NumPy fast-path for
    ``max_incoming_group_scaler``.
  - **Algorithms, GA patches, TS/NEB, minima search & runners (`algorithms/`, `ase_ga_patches/`, `ts_search/`, `minima_search/`, `param_presets.py`, `runner_*.py`)**:
    Passed full ``n_slab`` to GA relaxers on slab-search systems, checked
    ``moved_past_identity`` and top-layer repulsion in ``InPlaneSlideMutation``,
    used ``apply_constraint=False`` in ``bh_go``/``simple_go`` position resets,
    called ``_shrink_dr()`` on PG rejection, fixed ``rattle_mobile_slab_positions``
    partial-``inf`` rows, guarded NaN fitness/``raw_score`` in early stopping and
    ``Population``, removed unbounded ``Population.all_cand`` and dead clash
    helpers, combined ``_read_candidate_batch`` into one DB pass, and reused
    cached bond matrices in ``_rescue_best_candidate``; fixed split-reactant PBC
    swaps, multi-cell ``consistent_product_positions`` snapping,
    non-deepcopyable calculator crashes in ``neb_finalize``, ``surface_adsorbate``
    TS geometry resolution without ``adsorbate_definition``, ASE final-force
    error escalation, parallel NEB GPU cleanup, and
    ``NebRunConfig.from_resolved_knobs`` override precedence while slicing mobile
    atoms before ``bonded_pairs`` in surface symmetry alignment; re-sorted
    recovered parallel Hessian minima by energy, hoisted pre-flight validation
    and composition expansion before run-dir creation, defaulted ``EMT`` TS
    presets to ``use_torchsim=False``, validated ``optimizer_params`` slots/keys
    up front, avoided requiring MACE when a custom GO calculator is provided,
    rejected ``Pt(CO)0`` formulas, and tightened/consolidated the test suite.
- **Pre-v1.0.0 release-readiness audit, bug fixes, hot-path speedups & complexity reduction**:
  - **TS search, NEB & targeted presets (`ts_search/`, `param_presets.py`, `utils/run_helpers.py`)**:
    Added ``ts_target_mode`` / ``freeze_core_geometry`` parameters to
    ``get_ts_search_params`` and forwarded them from ``initialize_ts_params`` so
    targeted modes activate ``"auto"`` hop/RMS floors while preserving explicit
    user ``None`` opt-outs; flagged ``scgo_moiety_breaks_mic`` directly on any
    aligned mobile atom outside reactant's MIC Voronoi cell; removed the
    ``neb_interpolation_bond_tolerance_a`` gate from rigid-pose Slerp and
    ``FixBondLengths`` restoration; handled elementary single-bond
    formation/cleavage in ``classify_band``; respected ``dedupe_ts=False`` when
    ``tag_ts_in_db=True``; honored ``enable_cell_remap=False`` on unfixed slab
    atoms and preserved periodic wrap shifts on deferred adsorbate riders;
    honored ``FixAtoms`` in ``select_structure_pairs`` when ``n_slab=0``;
    deferred weighted-block ``similarity_pair_cor_max="auto"`` resolution until
    active-block symbol filtering and ordered ``neb_n_core_m`` inference before
    ``ts_minima_geo``; enforced ``require_first_order_saddle=True`` without
    evaluators, added ``n_imaginary_modes``/``saddle_verified``/``ts_mechanism``
    to ``ts_network_metadata.json``, enabled rotational Eckart projection for
    isolated gas clusters in periodic vacuum boxes, validated endpoint species
    before calculator checks in ``find_transition_state``, preserved cached
    energies on snapped frozen-core endpoints, unlinked stale endpoint XYZs on
    failed checkpoints, checkpointed completed parallel NEB step groups before
    subsequent groups, shared ``fp_cache`` across mechanism overlay metrics,
    evaluated only uncached images in ``prescreen_band_energies_batch``, and
    consolidated endpoint alignment, band setup, ``FixBondLengths`` extraction,
    and checkpoint serialization.
  - **Calculators, TorchSim, database & metadata (`calculators/`, `database/`, `metadata/`, `utils/mlip_extras.py`)**:
    Preserved ``UMA._hessian_calc`` across ``reset()`` (clearing stale results
    without reloading checkpoints), fixed ``cumsum["cell_offsets"]`` in
    ``_simstate_to_atomicdata_batch_compat``, guarded ``state.cell is None`` in
    UPET ``_compat_forward``, normalized ``cpu:0``/``mps:0`` in
    ``canonical_cuda_device_key``, synced ``TorchSimBatchRelaxer.model_kind``
    with detected model family, validated ``TorchSimPointGroupProjection``
    ``_local_offsets`` on multi-system construction, eliminated per-step CUDA
    syncs in UPET mixed-PBC checks, ``TorchSimFixBondLengths.adjust_forces``,
    and ``_TrackedNEBModel``, kept ``torchsim_constraints`` lazily imported from
    ``torchsim_helpers``/``torchsim_neb``, unified SHAKE/RATTLE setup and
    Reynolds averaging, simplified FairChem 2.27 compat probing and shared
    ``missing_mlip_extra_msg``; checked ``PRAGMA journal_mode`` when
    ``wal_mode=None``, consolidated ``setup_database`` into a single SQLite open,
    switched ``_filter_by_composition`` to read-only ``sqlite3`` probing,
    removed legacy JSON1 runtime probes, and deduplicated repeated ``row_id``
    entries in ``mark_final_minima_in_db``.
  - **Algorithms, GA patches, surface, cluster-adsorbate & system types (`algorithms/`, `ase_ga_patches/`, `surface/`, `cluster_adsorbate/`, `system_types/`)**:
    Eliminated 1-member population DB/log spam in ``Population.get_two_candidates``
    and ``_build_offspring_jobs_for_wave``, rescored final minima against the
    final reference pool in ``fitness_strategy="diversity"`` runs, propagated
    ``allow_cluster_fragmentation=True`` to all standard GA mutation operators,
    averaged accumulated per-tag clash shifts and made reconnection iterative
    and tag-aware in ``project_steric_and_connectivity``, prevented
    ``RattleMutation``/``AnisotropicRattleMutation`` from shattering rigid
    ``use_tags=True`` moieties on ``gas_cluster``, used ``apply_constraint=False``
    in ``bh_go._move_atoms``, preserved ``n_top_uniqueness`` and slab seating in
    ``bh_go`` under ``freeze_core_geometry``, prevented 1-moiety parent cloning
    in ``CutAndSplicePairing``, tracked ``last_attempt_count`` in
    ``PermutationMutation``/``ShellSwapMutation``, replaced full-table scans in
    ``_read_candidate_batch`` with filtered SQL, removed dead scaled-coordinate
    round-trips in ``CutAndSplicePairing``, and unified GA/BH setup helpers;
    guarded empty ``top_slab_idx`` and exempted rigid intra-fragment pairs in
    ``validate_supported_cluster_deposit``, fixed MIC ``z_j`` and wide-hollow
    bounds in ``_pythagorean_site_height_bounds``, prevented isotropic downward
    sphere fallback when ``uses_surface=True``, forwarded
    ``structure_min_distance_factor`` in deposition and ``adsorption_height_min``
    in ``_FragmentMutation``, compared site normals in
    ``dedupe_sites_by_point_group_orbits``, rejected empty ``adsorbate_symbols``
    and validated slab/mobile layout before in-place point-group rewrites,
    enforced strict integer bounds via ``validate_int_bounds``, eliminated
    redundant ``Atoms`` copies and double slab-layer clustering, and flattened
    deposition batch closures.
  - **Initialization, symmetry, runners, minima search & utils (`initialization/`, `symmetry/`, `minima_search/`, `runner_*.py`, `utils/`)**:
    Anchored ``_displace_along_free_axes`` finite-difference Jacobians on
    reconstructed symmetric positions, derived linear axial bond scales from
    ``clash_factor``/``connectivity_factor``, applied
    ``effective_clash_factor`` in ``_rescale_min_pairwise`` and
    ``_solve_clash_free_linear_step``, applied ``cell_side`` to exact polyhedra
    in ``generate_template_matches``, preferred exact polyhedra under
    ``template_type="auto"``, cached both ``sub`` and ``exact`` in
    ``_discover_all_candidates``, halved ``molsymm`` FFI calls in
    ``build_point_group_representation`` and pre-analyzed immutable seeds in
    ``assemble_symmetric_seeds``, canonicalized ``_PAIRED_RMSD_CACHE`` keys,
    added ``max_safe`` early-exit in ``_identify_safe_removal_candidates``, and
    consolidated ``rotate_atoms_randomly``, ``symbols_to_atomic_numbers``, and
    growth-order strategies; freed owned calculators before
    ``release_gpu_memory()`` and validated campaigns before loading MLIP models
    in ``runner_go.py``, centrally validated ``cluster_adsorbate_config`` /
    ``calculator_kwargs`` / comparator weights, rejected empty comma segments
    and leading-zero counts in ``parse_composition_arg``, aligned bare-surface
    ``n_slab >= n_atoms`` and non-finite checks in ``geometric_prefilter``,
    guarded empty ``Atoms`` in ``canonicalize_storage_frame``, used
    ``normalized_gok`` and strategy-aware energy logging in ``run_trials``,
    honored explicit ``relax_s`` in ``cpu_non_relax_seconds_from_timings`` and
    ``base_mutation_probability <= 0`` in ``get_adaptive_mutation_config``,
    cached ``DiversityScorer`` reference sums and bond scales, avoided
    non-periodic MIC matrices and redundant key sorts in ``comparators``,
    unified runner preambles, and consolidated/tightened the test suite
    (including unified parametrized GPU MLIP smoke tests); decomposed
    high-cyclomatic-complexity orchestrators (``run_transition_state_search``,
    ``bh_go``, ``ga_go``, ``select_structure_pairs``, ``run_trials``,
    ``interpolate_path``, ``constrained_vibrational_spectrum``,
    ``_relax_batch_once``, ``_finalize_neb_result``,
    ``create_mutation_operators``, and ``_align_matched_reps``) into focused
    helpers and removed 26 unused/never-passed private parameters.
- **Template initialization robustness (`templates.py`, `symmetry_templates.py`, `initializers.py`)**:
  - Preserved coordination-balanced surface/core alloy placement and
    ``[s_min, s_max]`` rescaling in ``_adjust_template_to_target`` instead of
    overwriting exact-size multi-element templates via ``_assign_exact_composition``
    (fixing clashes on high-size-mismatch alloys such as ``La2Ni11`` icosahedra).
  - Forwarded ``min_distance_factor`` and enforced GA ``blmin_ratio`` /
    ``steric_floor`` consistently across polyhedral builders,
    ``_validate_and_add_template``, ``_apply_template_rotation_and_validate``,
    and ``generate_symmetry_template_for_group``.
  - Made ``get_nearest_magic_number`` deterministic on ties (covering both
    equidistant magic bases in near-match discovery) and made near-match alloy
    base selection order-independent and hull-friendly for vertex removal.
  - Scaled default ``cell_side=None`` dynamically via ``compute_cell_side`` in
    ``generate_symmetry_template_for_group``, enabled ``pool_size=1`` Wyckoff
    packing fallback by default (bounded to ``n <= 60`` during broad
    auto-discovery, plus single-free-orbit radius hints, exact Wyckoff-plan
    pre-screening, and bounded deterministic retry) eliminating ~60–78% silent
    template misses on feasible ``T`` / ``Td`` / ``O`` / ``Oh`` / ``Ih`` sizes,
    and deep-copied cached ``Atoms.info`` to prevent cross-call tag mutation.
  - Forwarded ``target_point_group``, ``symmetry_tol``, and ``symmetry_rmsd_max``
    into ``plan_batch_initialization`` and init entry points in
    ``hierarchical.py``, ``deposition.py``, ``ga_common.py``,
    ``geneticalgorithm_go_torchsim.py``, and ``minima_search/core.py``.
- **Non-block structural comparator heteronuclear blindness (F1)**:
  ``get_sorted_dist_list`` now returns ``(z_i, z_j)`` (``z_i <= z_j``) pair-type
  keys covering both homonuclear and heteronuclear interatomic distances, and
  ``PureInteratomicDistanceComparator`` / ``DiversityScorer`` weight each pair unit
  by ``len(c) / total_pairs`` so heteronuclear clusters (including all-singleton
  and partial-singleton compositions) are accurately distinguished.
- **GA child metadata dict aliasing & symmetry tag loss (F83)**:
  ``scgo.symmetry.operators._finish_individual`` now detaches
  ``info['key_value_pairs']`` and ``info['data']`` from parent structures and
  preserves ``origin``, while ``_finalize_mutant`` initializes the child before
  ``preserve_mutant_symmetry`` so freshly written point-group tags are not wiped.
- **Dead ``except ValueError`` metadata-validation handlers (F2)**:
  ``load_minima_by_composition`` and ``write_final_minima`` / ``run_trials`` now
  catch ``SCGOValidationError`` alongside ``ValueError`` around stored-metadata
  validators, and an AST contract guard prevents future regressions.
- **Partially infeasible fragment cost matrix crash (F4/F62)**:
  ``_match_adsorbate_fragments_by_com`` now catches ``ValueError`` from
  ``scipy.optimize.linear_sum_assignment`` on partially infeasible fragment matrices
  and falls back cleanly to whole-block permutation matching.
- **SQLite WAL refusal, permanent ``readonly`` retry, and upgrade deadlocks (F20/F21/F23)**:
  ``apply_sqlite_pragmas`` logs refused PRAGMAs at WARNING and verifies
  ``PRAGMA journal_mode=WAL`` took effect before applying ``synchronous=NORMAL``;
  ``is_retryable_error`` treats ``readonly`` SQLite errors as permanent rather than
  transient; ``database_transaction`` defaults to ``isolation_level="IMMEDIATE"``
  to prevent deferred read-to-write upgrade deadlocks.
- **Fixed-weight GA baseline & breathing fallback tags (F36/F84)**:
  ``ga_go`` now gates ``operator_credit`` tracking, decay, and weight scaling on
  ``use_adaptive_mutations=True``, and ``BreathingMutation`` forwards
  ``split_tag_zero`` in its fallback projection path.
- **TorchSim MACE ``model_name=None`` & explicit dtype/device override warning (F10/F11)**:
  ``build_torchsim_params`` and ``dispersion_xc_for_mace_kwargs`` fall back to
  ``MATPES_R2SCAN_MODEL`` when ``model_name`` is ``None`` or blank, and
  ``TorchSimBatchRelaxer._sync_device_dtype_from_model`` logs a WARNING when
  overriding an explicitly supplied ``device`` or ``dtype``.
- **Per-composition isolation in ``run_go_ts_campaign`` (F16)**:
  ``run_go_ts_campaign`` now isolates per-composition failures (logging and
  continuing the campaign) instead of aborting and discarding completed results.
- **Single-member GA population deadlock (`geneticalgorithm_go_torchsim.py`)**:
  ``_build_offspring_jobs_for_wave`` now falls back to ``mutation_only=True``
  unary exploration when the active population collapses to a single unique
  structure (common on stiff/defected ``system_type="surface"`` slabs) instead
  of exhausting parent selection with zero offspring.
- **TorchSim live-VRAM calibration headroom & proactive NEB ``max_metric`` refresh (`torchsim_helpers.py`)**:
  Lowered ``TorchSimBatchRelaxer.target_vram_fraction`` default from ``0.95`` to
  ``0.70`` (preventing first-batch OOMs on large MACE/UPET slab batches) and
  checked incoming group metrics in ``_maybe_calibrate_batcher_vram`` so denser
  Stage-2 NEB bands re-probe cleanly instead of raising ``max_metric`` errors.
- **Kaggle & Modal GPU CI fixtures (`kaggle-gpu.yml`, `modal-gpu.yml`, `kaggle_run_kernel.py`)**:
  Serialized Kaggle MACE/UPET jobs (``max-parallel: 1``) with staggered Saturday
  cron, extended push retries (30×30s), stale ``ERROR``/``CANCEL`` polling grace,
  added ``benchmark/__init__.py`` + ``pythonpath = .`` to prevent Kaggle's
  pre-installed ``benchmark`` package from shadowing local benchmark tests, added
  a ``suite`` (``all``/``mace``/``upet``) dispatch filter to ``modal-gpu.yml``,
  and tidied the skipped UMA job name.
- **High-severity correctness fixes (H1–H5)**:
  - **H1 (`metadata/persist.py`)**: ``mark_final_minima_in_db`` now requires
    either a ``run_id`` tag or explicit ``db_paths`` (refusing broad cross-run
    ``run_*/**/*.db`` globs) and filters ``final_id`` row matches by ``run_id``
    so foreign runs' databases are never tagged on ``final_id`` collision.
  - **H2 (`minima_search/core.py`)**: ``_validate_candidates_parallel`` no longer
    swallows ``SCGORuntimeError`` (or 100% worker failures) into an empty result,
    restoring the sequential validation fallback; sequential validation likewise
    raises ``SCGORuntimeError`` when all candidates raise exceptions.
  - **H3 (`calculators/torchsim_constraints.py`, `symmetry/constraints.py`)**:
    ``build_torchsim_point_group_from_ase_batch`` omits systems whose point-group
    representation fails to build (snapping valid entries on build), raises
    ``SCGORuntimeError`` if representation lookup ever fails during projection,
    and preserves non-finite and off-manifold forces verbatim instead of zeroing
    forces into false ``fmax == 0`` convergence.
  - **H4 (`ts_search/transition_state.py`, `ts_search/parallel_neb.py`)**:
    Decoupled pre-NEB ``validate_initial_neb_energy_profile`` from
    ``max_endpoint_mismatch is not None`` via
    ``should_prescreen_neb_energy_profile`` so bare ``gas_cluster`` runs actually
    enforce ``min_saddle_prominence`` and ``neb_max_spurious_barrier`` on both
    serial and parallel backends.
  - **H5 (`tests/cluster_adsorbate/test_general_adsorbate.py`)**: Replaced
    ``before = ads_def`` aliasing with ``copy.deepcopy(ads_def)`` so the
    no-mutation assertion genuinely detects in-place list mutations.
- **Transition-state search robustness (`scgo/ts_search/`)**:
  - ``write_final_unique_ts`` now checks for candidates before touching
    ``final_unique_ts/`` (preserving prior final TS files on empty reruns) and
    prunes stale ``.xyz`` files only after writing new outputs.
  - ``tag_unique_ts_in_databases`` retries and fails closed on DB read errors,
    keys canonical TS entries on endpoint identity, and lets a strictly
    lower-energy TS supersede and demote prior canonical rows.
  - Gated canonical TS publication on verified saddle order
    (``require_first_order_saddle=True`` rejects ``n_imaginary_modes != 1`` when
    evaluated) and persisted ``n_imaginary_modes`` in summaries and DB tags.
  - Persisted and restored ``FixAtoms`` / ``FixBondLengths`` constraints across
    NEB resume (with legacy fallback from endpoint minima), unified TorchSim
    relaxer bootstrap and skipped-pair persistence across serial/parallel
    backends, removed the dead ``parallel_neb_max_batch_atoms`` params branch,
    and applied uniform per-pair/per-composition exception isolation.
- **Surface, adsorbate, and calculator hardening (`scgo/surface/`, `scgo/cluster_adsorbate/`, `scgo/calculators/`)**:
  - Enforced strict ``< detected_layers`` bounds for ``n_relax_top_slab_layers``
    and ``n_fix_bottom_slab_layers`` consistently across config, constraints,
    and partition (setting ``n_relax_top_slab_layers=None`` for 1-layer graphene),
    unified the canonical top-layer definition via ``top_slab_layer_indices``
    (preventing validation against frozen subsurface metal layers), consolidated
    altitude-aware periodic MIC stencils in ``scgo.utils.geometry_math``, unified
    the duplicate deposition pose loops, added fresh-core retry and ``n_jobs``
    parallelism to seeded batch deposition, enabled ``defect_bias_probability=0.5``
    on ``make_n_doped_graphite_surface_config`` (and wired defect bias into
    adsorbate-only deposition), and threaded species-aware vdW stacking cutoffs
    so physisorbed deposits work end-to-end on graphite.
  - Clamped out-of-range fragment ``anchor`` and ``bond_axis`` indices via
    shared ``resolve_fragment_local_anchor_and_bond_axis`` across ``reposition``,
    ``detach``, ``placement``, and ``hierarchical``.
  - Replaced modulo ``% n_atoms`` index wrapping with strict
    ``normalize_atom_index`` in ``FixAtoms`` and ``FixBondLengths`` collectors,
    guarded non-finite energies/positions against entering DB ``raw_score`` or
    GA ``Population``, avoided duplicating live ``float64`` MACE checkpoints in
    VRAM during Hessian evaluation (and evicted Hessian caches on OOM), removed
    dead D3-on-UPET/UMA Hessian calls, replaced ``inspect.getsource`` compat
    checks with version/probe checks and ``FairChemModel.__new__`` with a
    ``ModelInterface`` wrapper, and standardized ``release_gpu_memory(device=...)``.
- **Database, GA, symmetry, initialization, and utils cleanup**:
  - Unified registry root resolution across ``*_searches`` and ``run_*`` layouts,
    bounded ``load_reference_structures`` memory with a max-heap when rows lack
    ``raw_score``, normalized signed-zero ``final_id`` and cleared inherited
    ``final_id`` on Basin Hopping moves, decoupled cosmetic ``run_id`` DB
    back-fill from the read retry closure, restored ``calculator.directory`` via
    context manager, reconciled ``_simple_keys`` with
    ``_VALID_ALGO_PARAMS["simple"]``, and cloned cached ``Atoms`` on return from
    ``SCGODatabaseManager``.
  - Guarded ``np.linalg.eigh`` against ``LinAlgError`` and missing ``confid``
    keys in ``CutAndSplicePairing``, ran frozen core/adsorbate restoration before
    the fast geometric prefilter, hardened GA worker failure / zero-offspring
    handling, removed unreachable variable-cell crossover and dead
    ``smart_facet_filtering`` / ``PRESET_AGGRESSIVE`` / ``PRESET_TS_NETWORK``
    aliases, unified the affine-basis symmetry packers and Prim's MST helpers,
    added a tolerance cutoff to ``_representative_multiplicities``, separated the
    empty-core symmetry contract from ``"Kh"``, raised ``SCGOValidationError``
    for unknown template elements and ``pair_cor_max <= 0.0``, stopped polluting
    ``atoms.info`` with dedup cache markers, replaced all runtime ``assert``
    statements in ``scgo/`` (enforcing Ruff ``S101``), promoted cross-subpackage
    shared helpers to public names, and tightened the test clash oracle default
    from ``0.4`` to ``0.7``.
- **Pre-0.9.8 release review hardening**:
  - **Calculators, TorchSim, GA & BH**: Replaced top-level
    ``torch_sim.transforms.complete_cell`` import with a lazy fallback and
    lazy-loaded ``torchsim_constraints``; fixed unverified ``b_accepted`` on
    VRAM calibration OOM, non-finite ``relax_converged=True`` / static
    ``final_fmax`` masking, thread-unsafe stdout/warnings toggling inside
    ``GpuRelaxWorker``, ``GpuRelaxResult.relax_steps`` propagation, non-finite
    guards in ``_write_relaxed_candidate`` and ``bh_go``, single-member GA
    self-crossover fallback, narrowed GA worker exception catching, locked
    FairChem/Metatomic runtime patches, deep-copied ``AseBatchRelaxer`` inputs,
    and single-pass steric projection in ``BreathingMutation`` /
    ``MirrorMutation``.
  - **Symmetry & initialization**: Decoupled matrix/axis alignment tolerances
    from Cartesian ``tol`` and removed ``O(|G|^2)`` normalizer enumeration in
    ``align_operations_to_target``; fixed ``_finish_individual`` metadata
    aliasing/tag loss; added ``occupies_origin`` tracking, origin-free plan
    filtering before slicing, L-BFGS-B solve caps, and pruned seed-spec search;
    fixed ``random_spherical`` ``clash_factor=steric_floor``; removed
    ``Atoms.info`` leaks from template rotation caching, made symmetry template
    seeding/caching order-independent, sorted template dedup by weight priority,
    and centralized ``resolve_active_point_group``.
  - **TS search, surface, DB, utils & CI**: Unified TorchSim band usability
    checks and fail-closed ``is_verified_first_order_saddle`` across serial,
    parallel, resume, and export; made ``ts_network.py`` canonical TS
    superseding atomic with legacy key fallback; restored legacy resumed
    constraints from ``min_i``; narrowed TS exception handlers; fixed
    ``resolve_slab_stacking_cutoff`` false vdW trigger on ``adsorption_height_max``,
    multi-sublayer vdW detection (MoS2), adsorbate-only vdW slab validation,
    decoupled physical validation/deposition MIC (``resolve_physical_mic``)
    from ``comparator_use_mic``, and
    ``SurfaceSystemConfig.layer_cluster_threshold_ang``; fixed heteronuclear
    intra-block comparator blindness, ``is_true_minimum`` ``SCGORuntimeError``
    propagation, SQLite retryable lock propagation in PRAGMA/index setup,
    ``compute_final_id`` ``-0.0`` coordinate normalization, spawn-safe parallel
    validation, ``kaggle_run_kernel.py`` polling/timeout hardening, CI
    concurrency groups, and ``tests/conftest.py`` CWD isolation.

### Removed

- Deleted dead / zero-production-caller code and redundant duplicate helpers:
  ``OverlapReliefMutation``, ``CustomPermutationMutation``,
  ``DatabaseDiscovery``, ``retry_on_lock``, ``auto_niter``,
  ``auto_population_size``, ``is_dispersion_contact``,
  ``clear_blmin_threshold_cache``, ``use_adaptive`` parameter on
  ``create_mutation_operators``, disabled ``neb_surface_lattice_rotation``
  Kabsch path, unused ``neb_surface`` helpers (``_rotation_about_normal``,
  ``inplane_symmetry_matrices``, ``count_imaginary_frequencies``,
  ``mass_weighted_hessian_omega2``, ``count_imaginary_modes_from_forces``), and
  superseded private wrappers (``_torch_dtype``, ``_slab_uses_pbc``,
  ``_perpendicular_unit``, ``_max_pair_threshold``,
  ``_top_layer_atom_indices``, ``_layer_indices_by_clustering``,
  ``_place_cluster_above_slab``, and ``place_multi_atom_seed_on_facet``).

## 0.9.7

### Added

- Official Python 3.14 support alongside Python 3.12 and 3.13: PEP 639 SPDX packaging
  metadata, clean `scgo`-only universal wheel discovery (`include = ["scgo*"]`), full
  CPU CI matrix across Python 3.12/3.13/3.14 for `[mace]`, `[uma]`, and `[upet]`, and
  out-of-tree universal wheel smoke verification across Python 3.12, 3.13, and 3.14
  prior to PyPI publishing.
- Analytical backpropagation Hessians (`get_hessian(atoms)`) for `MACE` (+ chunked
  r²SCAN-D3), `UMA` (non-Nitro FairChem `eSCN`), and `UPET` (live `AtomisticModel`
  under `SDPBackend.MATH`, conservative & `non_conservative=True`), dispatched
  through `TorchSimBatchRelaxer.get_hessian` with an unconstrained `0.002` Å
  central-FD fallback.
- Constrained TS vibrational characterization (`constrained_vibrational_spectrum`,
  mass-scaled `effective_imag_freq_threshold`) projecting `FixAtoms`, Riemannian
  `FixBondLengths` curvature, and free-gas Eckart modes (`n_imaginary_modes`,
  `ts_imaginary_freq_cm`, `ts_mode_tangent_overlap`).
- Native multi-band TorchSim CI-NEB (`TorchSimBatchRelaxer.relax_neb_bands`) using
  `torch_sim.workflows.neb.neb_forces`, `SimState.group_idx`, static endpoint
  caching, two-stage valley pre-relaxation, and runtime live-VRAM batch
  auto-calibration (`parallel_neb_max_batch_atoms="auto"`).
- Advanced nanoparticle+adsorbate mechanism targeting (`go_target_mode` /
  `ts_target_mode`: `"adsorbate_repositioning"` vs. `"nanoparticle_restructuring"`,
  Cartesian saddle-mode block weights, and `ts_mechanism` classification) plus
  rigid-core GO/NEB (`freeze_core_geometry=True`, `reference_core`) on
  `gas_cluster_adsorbate` and `surface_cluster_adsorbate`.
- Exact 2D periodic Voronoi minimum-image distance helper
  (`in_plane_mic_distance_sq`), adaptive bimodal crystallographic slab-layer
  clustering (`resolve_layer_cluster_threshold("auto")`), covalent-radius-relative
  steric projectability checks (`is_blmin_projectable`), and cached GPU Reynolds
  point-group projection (`TorchSimPointGroupProjection`) with zero per-step CPU
  `molsymm` round-trips.

### Fixed

- Periodic NEB consecutive-image minimum-image unwrapping and symmetric percolating 2D
  periodic slab-layer MIC atom matching (`surface`, `surface_adsorbate`), plus
  Gauss-reduced 2D Voronoi lateral MIC (`gauss_reduce_2d_vectors`,
  `in_plane_mic_distance_sq`) across highly skewed cells, planar site caching,
  unwrapped periodic fragment placement, slab clash lifting/seating, and deposition.
- Cluster-adsorbate TS pair selection, pre-NEB path validation, and IDPP hop
  bucketing: `"any"` target-mode endpoint-mismatch and core-RMS `"auto"` gates cover
  elementary single-bond core isomerizations while damping multi-site antipodal
  adsorbate sweeps, `validate_initial_neb_path` splits core vs. adsorbate
  displacement gates and checks mobile–slab penetration (including single-adatom and
  rigid-moiety hops), and `_prioritize_adsorbate_pairs_by_idpp` preserves Tier-1
  backfill behind Tier-2 robust interiors.
- Constrained vibrational and saddle classification parity across `is_true_minimum`,
  `AseBatchRelaxer`, `TorchSimBatchRelaxer`, and NEB TS analysis: full 3D principal-axis
  Eckart rotation projection for arbitrarily oriented linear molecules (`3N - 5`
  modes), top-layer slab Hessian DOFs when `fix_all_slab_atoms=False`, Riemannian
  `FixBondLengths` curvature correction, and raw unconstrained central-FD force
  evaluation.
- TorchSim batch relaxer and MLIP calculator hardening: monotonic VRAM
  auto-calibration re-probing when batch sizes grow, scoped GO vs. NEB OOM scaler
  isolation, permuted `TorchSimPointGroupProjection.select_constraint` alignment,
  supplied-model `get_hessian` resolution, `InnerDelegatingCalculator` `charge`/`spin`
  cache invalidation, and `UPET` non-conservative single-point/Hessian compatibility.
- GA and GO search correctness: multi-fragment adsorbate rigid-CoM breathing,
  flattening, mirror, and PBC-unwrapped crossover/mutations; mutable-core `(tag=0, tag=0)`
  clash checking and intra-core rattle/twist/relief (`split_core_tag`);
  `slab_is_search_target` `n_slab_deposit` propagation across `ga_go`, `bh_go`, and
  `simple_go`; and unique-entry UCB bandit credit (`_scgo_entered_unique`) alongside
  undecayed `raw_trials` / `raw_unique` logging.
- `run_go_ts_campaign` composition-key resolution (`NameError` fix) and independent
  GO/TS/per-composition child-seed derivation; `mark_final_minima_in_db` updates ASE
  SQLite key-value index tables via `db.c.update(...)` so `select(final_unique_minimum=True)`
  queries work; and `database_retry` propagates permanent SQLite and `OSError`
  failures immediately even under `HPC_DATABASE_EXCEPTIONS`.
- Fixed-cell TorchSim NEB FIRE `init_kwargs` filtering, `[mace]` `torch>=2.8.0,<2.16`
  compatibility with `e3nn` and `nvalchemi-toolkit-ops[torch]==0.4.1`, Linux-scoped
  `nvidia-nccl-cu12>=2.28`, and hardened PyPI/Modal/Kaggle CI workflows.

### Changed

- Upgraded `torch-sim-atomistic` to `0.7.0` (`fairchem-core>=2.26.0`,
  `metatomic-ase>=0.1.4`, `metatomic-torchsim>=0.1.7`), migrated TorchSim
  constraints onto `SystemConstraint` and `torch_sim.transforms`, removed the
  `vesin==0.6.0` pin, and added self-disabling `(n_systems, 3)` `SimState.pbc`
  compatibility patches.
- Standardized GO, BH, uniqueness, slab-layering, and TS presets and direct helper
  defaults onto covalent-radii- and composition-scaled `"auto"` sentinels
  (`energy_tolerance`, `comparator_pair_cor_max`, `similarity_pair_cor_max`,
  `imag_freq_threshold`, `layer_cluster_threshold_ang`, `max_endpoint_mismatch`,
  `neb_n_images`, `neb_spring_constant`, `neb_steps`, `dr`, `temperature`, and
  rattle amplitudes), unified OOM chunk backoff (`_run_items_recovering_oom`) and
  GPU cache release (`release_gpu_memory`), and bounded nested initialization,
  deposition, and mutation retry loops.
- Consolidated the test suite into modular domain test modules with full static
  `mypy` parameter/return annotations and expanded `tests/test_marker_contract.py`
  to enforce repo-wide orphan-bytecode and optional-MLIP collection checks.

### Removed

- Legacy batch-NEB / FIRE modules (`scgo/ts_search/force_batch.py`,
  `ParallelNEBBatch`, `TorchSimNEB`, and `variable_spring_constants`),
  deprecation shims and aliases (`cleanup_torch_cuda`, `_filter_torchsim_params`,
  `run_ts_search(cluster_adsorbate_config=...)`, `"core_restructuring"`,
  `adsorbate_pair_select_cap`), and standalone `scripts/check_orphan_pyc.py`.

## 0.9.6

### Added

- `effort="benchmark"` preset tier (~55% of production GA and floored NEB budgets)
  across `get_torchsim_ga_params`, `get_uma_ga_benchmark_params`,
  `get_upet_ga_benchmark_params`, and `get_ts_search_params`, plus a 200-step
  local-relaxation floor for low-effort `gas_cluster_adsorbate` runs.
- Defected-graphite metadata keys `vacancies_removed_original_indices_zero_based`
  and `vacancies_sublattice` (`"alpha"` atop lower-layer carbon vs `"beta"` over
  hexagon center for `layers >= 2`), and optional `target_tags` scoping on
  `InPlaneRotateMutation`.
- Multi-backend CUDA smoke, parity, and HOPG Bernal-AB / defected-graphite
  relaxation tests across MACE, UMA (`uma-s-1p2p1`), and UPET (`pet-mad-s`
  `v1.6.0`), along with `vulture` and `mypy` enforcement in CI.

### Fixed

- Graphite slab construction (`build_graphite_slab` and HOPG/defected/N-doped
  presets) uses the primitive-cell Bernal AB shift `(2 * a1 + a2) / 3` at exact
  `3.35` Å interlayer spacing and `vacuum / 2` `z`-centering, with `a=2.46`
  pinned explicitly. Multi-vacancy defect-biased deposition samples uniformly
  across `vacancies_cartesian_angstrom` instead of targeting only the first
  vacancy.
- Slab-as-target GA (`surface` and `surface_adsorbate`) preserves periodic
  2D-sheet orientation and Bernal stacking: `surface_adsorbate` scopes
  `in_plane_slide` and `in_plane_rotate` to the adsorbate tags, fixed-cell
  `CutAndSplicePairing` leaves periodic slab sheets unrotated,
  `SurfaceSlabStartGenerator` damps clashing/disconnecting rattle draws, and
  bare-surface storage validation enforces mobile clash, penetration, and
  layer-stacking delamination checks when `n_slab_deposit` is provided.
- UPET (`upet.ase.UPETCalculator`) disables `nvalchemiops` on both
  `metatomic_torchsim` and `metatomic_ase` so 2D-PBC graphite slabs use `vesin`
  on CUDA without neighbor-list feasibility errors, and
  `try_extract_torchsim_model_from_upet_calculator` unwraps bound `model()`
  methods to share the live `AtomisticModel` without double checkpoint loads.
- MACE single-property evaluations (`get_forces()` without a prior energy call)
  include and cache both energy and forces for the r²SCAN DFT-D3(BJ) correction.
- FairChem / UMA TorchSim evaluations forward `Atoms.info["charge"]` and
  `Atoms.info["spin"]` via `system_extras` and preserve `float64` all-electron
  energy sums across ASE and TorchSim paths.
- `TorchSimFixBondLengths` and `TorchSimPointGroupProjection` remap active/sliced
  atom indices cleanly when `InFlightAutoBatcher` permutes systems, and
  `prepare_atoms_for_xyz_export` decodes `"j:..."` JSON-prefixed string tags on
  in-memory structures before `extxyz` serialization.

### Changed

- Default UPET checkpoint version (`DEFAULT_UPET_VERSION`) is now `"1.6.0"`
  (`pet-mad-s v1.6.0`).
- Minimum `libmolsymm` dependency is now `>=3.1.0`, with improved compact
  Wyckoff orbit-packing heuristics during symmetric gas-cluster initialization.
- Runner `params`, `go_params`, and `ts_params` type annotations accept
  read-only `Mapping[str, Any] | None`.

## 0.9.5

### Added

- Point-group search via `libmolsymm`, with corrected symmetry operators and
  exact/soft constraints across init, GA, and BH. Unconstrained fragment moves
  stay clash-free under the production validation gate.
- Wyckoff template seeding for gas-phase runs. Exact init budgets reserve
  non-template slots so large Wyckoff catalogs cannot dominate the population.

### Fixed

- Multi-run TS DB tagging, resume-safe GA logs, clean-delete failures, and
  shared minima collection. Discovery, fitness persistence, and logging paths
  no longer drop or mis-attribute results across runs.
- Silent correctness holes in run-id attribution, DB-seed validation shortcuts,
  and TS/NEB/GA error paths that previously swallowed config mistakes.
- Exact-gas crossover children stay connected. Slab pairing bounds require the
  fragment wrapper so MIC unwrap failures cannot pass the geometry gate.

### Changed

- Missing MLIP / TorchSim extras and conflicting stacks raise
  `SCGOConfigurationError` (install hint preserved). Identity geometry checks
  use `rtol=0.0`. Deposition connectivity honors a caller-supplied cluster
  adsorbate config; previous-run loading follows discovery's formula-or-atom
  probe. Unused `neb_disable_alignment` and streaming TS filter knobs are gone.
- Mutation operators share one `get_new_individual` and creator setup.
  Descriptions stay `mutation: <name>` from the descriptor.
  `CustomPermutationMutation` stays `mutation: permutation`.
- UMA and UPET share the inner-calculator `calculate` path. Checkpoint
  loading is unchanged.
- Fragment detach and reposition share template lookup. Detach still allows
  a disconnected mobile region.
- Structural validation flags travel as one `StructureValidationPolicy`
  inside GO and TS. `ga_go`, `bh_go`, `simple_go`, and
  `run_transition_state_search` keep the same keyword arguments.
- Low-effort UMA and UPET presets stamp seed, surface config, and the
  reduced budget in one place. MACE TorchSim still leaves `params["seed"]`
  unset when `seed` is omitted.
- Verbosity logs, connectivity scale bounds, atomic JSON writes, and
  TorchSim Hessian force reads each go through one helper.
- TS preset overlays no longer repeat values already set by the parent dict.
  Resolved defaults stay the same.
- A global connectivity spec with no factor raises `SCGOValidationError`,
  including under `python -O`. Merging TS calculator kwargs no longer uses
  `assert`.
- Comments and docstring paragraphs that restated the next sentence are
  gone. The cut-and-splice citation stays.
- UMA and UPET default checkpoints live in `DEFAULT_UMA_MODEL`,
  `DEFAULT_UMA_TASK`, `DEFAULT_UPET_MODEL`, and `DEFAULT_UPET_VERSION`.
  Presets, calculators, and the benchmark CLI read those names.
- TS verbose logs follow the runner allowlists. Calculator kwargs and
  TorchSim objects stay on their own lines.
- Pairwise distances, axis-angle rotations, and unit vectors share one
  helper. A near-zero vector is `[0, 0, 1]`. A rotation axis shorter than
  `1e-10` stays the identity.
- TorchSim model names are built once. Device, batch caps, and a live model
  stay with the caller that already set them.
- Cluster and slab fragment placement share one loop. Slab clash targets and
  `uses_surface` stay with the caller.
- Site-type tallies go through `record_site_type`.
- Tag-targeted breathing, in-plane slide, and flattening unpack the mobile
  region once. Clash checks that already meant self-clash or slab clash use
  `_mobile_clashes`.
- GO and TS campaign prep share the system-type and surface checks.
  `bh_go` and `ga_go` signatures are unchanged.
- `psutil` is no longer a dev dependency. Pytest collects with its default
  directory exclusions. A check fails when `tests/` has bytecode whose
  source file is gone.
- GO+TS preparation validates the resolved surface, including a slab that
  arrives only inside params. Single-run and campaign share that preamble.
  TS search and the TS campaign share theirs. Optimizer-slot identity keys
  are rejected in the existing resolve step.
- `analyze_disconnection` uses the minimum image for the closest-pair gap
  when `use_mic` is set.
- Population insertion breaks raw-score ties with the same relax-id order
  as init and update.
- Adsorbate-only hierarchical batches record the last site type, so later
  structures in the batch see it.
- TorchSim treats `uma` as FairChem and `metatomic` as UPET in both param
  building and model loading. Calculator names are normalized in one place.
  MatPES defaults use `MATPES_R2SCAN_MODEL`.
- A packed gas cluster still gets a rotational move. Untagged / whole-mobile
  twist tries a fixed descending ladder ``[π, 2.0, 1.0, 0.5, 0.2]`` so smaller
  angles recover when large ones clash; the cap shifts outward by the blmin
  gap that rotation opens. Tagged-moiety rotations still span ``[min_angle, π]``.

## 0.9.4

### Changed

- **Bond cutoff, steric floor, and clash cap are covalent-radius scales.**
  Bonds use `1.2` times the Cordero sum (float or the existing element/pair
  forms). Kept structures clash below `0.7`. The prefilter and NEB prescreen
  use `0.4` (`neb_prescreen_clash_distance`, every system type). Heights
  default to `None` and come from that floor and cutoff; an explicit window
  is intersected with them. Hydrogen contacts use the same bond thresholds.
- **Automatic GA and basin-hopping budgets follow a lattice-animal count.**
  The slot count is that arrangement count relative to a unary 10-atom vacuum
  cluster, tempered by a growth factor of 0.03. The factor is the shared slope
  of log(effort) against log(arrangements) for gas-phase MACE first-hit runs
  of Pt4–Pt11 and published Lennard-Jones waiting times. Generations follow
  how many atoms are moving (offset 3, slope 35, clipped to 3–1000). Extra
  slots widen the population, up to 1000. A supported cluster uses the same
  growth and only the four rotations about the surface normal, so it asks for
  slightly more slots than the vacuum cluster of the same size. The atom-count
  floor keeps that increment small until the population widens. A three-atom
  basin-hopping run uses the hop count set by that atom count. A bare slab
  uses that same hop count. Molecules on the slab scale the hop count by the
  site term, while the genetic algorithm still scales its slot square. Local
  relaxation and NEB step counts stay on their own curves.
  See the search-effort page in the docs.
- **One GPU relax worker per GA run.** Offspring construction overlaps the
  CUDA batch relax (double-buffered waves when `batch_size` is set; `None`
  stays on the full in-flight path). The CPU/GPU pipeline is keyed on that
  worker, not a separate flag.
- **MLIP extras move to `mace-torch==0.3.17`, `torch-sim-atomistic==0.6.2`,
  and `upet>=0.3.1`.**

### Fixed

- Cluster+adsorbate cut-and-splice no longer treats the whole metal core as one
  rigid tag-0 block. Core atoms are cut individually (`split_core_tag`);
  adsorbate fragments stay rigid. Monoatomic adsorbates (e.g. Ag₄+O) were
  failing `minfrac` on every pairing attempt. Generation logs count unary
  mutation-only successes separately from true crossover.
- A TorchSim relaxation that hits Warp's CUDA pool (`Failed to allocate N
  bytes on device 'cuda:0'`) releases PyTorch's cache and the Warp pool, then
  retries the same batch. A batch that still does not fit is split in half.
  That failure used to abort the search: the exception text does not contain
  "out of memory", so the existing guard never saw it.
- Surface NEB alignment ranks one shared Cartesian lattice image per bonded
  mobile fragment. Minimum-image scores were blind to that shift, and a
  per-atom wrap tore a deposit that straddled the cell. Lone adatoms still
  wrap by minimum image. Bent-fragment placement uses the rotation that
  reaches the product pose, and in-plane Kabsch overlays both centers of mass
  in the surface plane.
- A frozen support is included in GO and TS uniqueness at the low slab weight,
  so two adsorption sites of the same cluster stay distinct while a lattice
  translate still matches under minimum-image distances. Sorted-distance
  scores no longer depend on argument order, a point-collapsed geometry does
  not match a real cluster, and the fingerprint cache drops an in-place edit
  that keeps the coordinate sum.
- XYZ export no longer crashes when `FixBondLengths` leads ASE's `move_mask`.
  Constraints are cleared on a write-only copy, and `FixAtoms` stays before
  `FixBondLengths` on reconstruct.
- ASE NEB and extxyz export warnings are silenced. `improvedtangent` stays
  the default, and non-JSON `atoms.info` (`adsorbate_info`) is dropped before
  XYZ write.
- Serial and parallel NEB weight surface springs from the current image
  energies before projecting forces, including the first step. The parallel
  batch reports the force maximum on the geometry after the last FIRE move,
  and each band's climbing stage keeps that band's own remaining steps.

### Docs

- Lattice rotation, benchmark `--backend upet`, and `scgo.configure()` match
  the code. Example scripts drop the repeated preset essay.
- Uniqueness and surface NEB prep describe the frozen-support block and the
  shared lattice image.

## 0.9.3

### Changed

- **Default MACE is MatPES r²SCAN plus DFT-D3(BJ).** `mace_matpes_0` now
  adds the simple-dftd3 r²SCAN correction (`dispersion_xc="r2scan"`) on both
  the ASE calculator and the TorchSim relaxer, using one `D3DispersionModel`.
  Pass `dispersion_xc=None` to recover the bare checkpoint. Other MACE
  checkpoints reject that correction. Minima from earlier `mace_matpes_0`
  runs are not comparable; output directory names are unchanged.
- **UMA preset checkpoint is `uma-s-1p2p1` with task `oc25`.** That task
  already includes RPBE+D3, so SCGO does not add a second correction.
  `uma-s-1p2p1-ft-d4rev` (`omol` only) and `uma-s-1p2p1-ft-r2scan` (`omat`
  only) are opt-in. The r²SCAN fine-tune is non-magnetic and is not wrapped
  with DFT-D3. The `[uma]` extra now requires `fairchem-core>=2.25.0`.

## 0.9.2

### Changed

- **GA offspring reject near-identity operators and credit useful ones.**
  Mutations that leave geometry effectively unchanged (or that cannot improve
  it) now fail closed so relaxations are not wasted on no-ops: clash-free
  `overlap_relief` returns `None`; breathing / in-plane slide enforce minimum
  scale and displacement; shared connected-acceptance can reconnect a near-
  fragmented candidate once instead of rejecting it. Offspring workers draw
  mutations with `draw_successful_mutation` (up to three distinct ops), can
  emit unary exploration (`twist` / few-atom kick) under stagnation with
  crossover fallback, and tag `mutation_operator` so post-relax uniqueness
  updates operator credit. Generation mix shifts exploratory → local over the
  run; credit scale / decay / snapshot adapt the selector weights.
- **Smarter cut-and-splice before ranked cuts.** Pairing aligns the moving
  parent to the reference (principal axes; surface keeps the normal fixed),
  then runs align → jitter → random relative rotation passes on fixed-cell
  cuts. Variable-cell pairing ranks axis-aligned cuts and rebuilds after
  translation. Exploratory DualCut can prefer unbalanced cuts
  (`prefer_unbalanced`); stoichiometry repair pops groups closest to the
  plane. DualCut tries the alternate mode once if the first fails.
- **Rattle attempt budget is a fixed 16-step schedule.** `RattleMutation` /
  `AnisotropicRattleMutation` no longer anneal through a 1000-attempt budget
  with a `patience` cutoff; they use two strength tiers (8 + 8 attempts) and
  still track `last_attempt_count`.

### Fixed

- Docs build no longer treats a private-helper Sphinx `:func:` link in
  `draw_successful_mutation` as a nitpicky error (use plain code markup).

## 0.9.1

### Changed

- **Default uniqueness energy tolerance raised to 0.1 eV**
  (`DEFAULT_ENERGY_TOLERANCE`) and **cumulative geometry tolerance to 0.05**
  (`DEFAULT_COMPARATOR_TOL`). Applies to GO `energy_tolerance` /
  `comparator_tol` and TS `minima_energy_tolerance` / `ts_energy_tolerance` /
  `similarity_tolerance`. Supported clusters (`surface_cluster`,
  `surface_cluster_adsorbate`) keep the tighter `comparator_pair_cor_max`
  of `0.45` Å and now share the same cumulative tolerance as other types
  (the previous `0.010` override is removed).

### Fixed

- Cu2 TS integration fixtures use distinct bond lengths so loosened uniqueness
  defaults still leave multiple endpoints for pairing (CI no longer collapses
  the parallel-NEB / robustness suite).

### Docs

- Document `surface_cluster` NEB gates and policy-locked lattice rotation.

## 0.9.0

### Fixed

- TS pre-pair minima dedupe is now **partition-aware** for slab-search types
  (`surface`, `surface_adsorbate`): the comparison window is the mobile
  partition `[fixed | top layers | adsorbate]` tail, matching the GO-phase
  `search_mobile_count` contract. Distinct top-layer registries no longer
  collapse because the frozen slab dominated (or diluted) the fingerprint, and
  bare `surface` runs no longer compare the full frozen structure.
- `layer_cluster_threshold_ang` is now actually applied on the TS path: NEB
  endpoint `FixAtoms` attachment forwards the configured threshold instead of
  silently using the module constant.
- The IDPP priority screen honors the resolved per-system
  `min_saddle_prominence` / `neb_max_spurious_barrier` knobs (previously
  hardcoded screen defaults applied), and forwards
  `neb_interpolation_bond_tolerance_a` to interpolation on both the IDPP
  screen and the parallel NEB runner — matching the serial path.
- Direct calls to `run_transition_state_search` that omit NEB knobs now resolve
  them from the same per-system presets as `get_ts_search_params`
  (adsorbates: spring `0.5`, steps `4000`, climb; surfaces: steps `2000`;
  shared `neb_fmax=0.20`). High-level runner behavior is unchanged.
- Surface TS runs warn when `comparator_use_mic=False`: the knob affects GO
  comparators only; TS dedupe/pairing/NEB force MIC for surface types.
- `run_trials` logs which value wins when a `comparator_n_top` override differs
  from the resolved `search_mobile_count`.
- Basin-hopping surface validation again raises `SCGOValidationError` (not
  `AssertionError`) when `surface_config` is missing; core/adsorbate partition
  details do the same for a missing `adsorbate_definition`.
- IDPP wipeout and clash / barrier / prominence rejects name the knobs to
  change (`neb_prescreen_clash_distance`, `neb_max_spurious_barrier`,
  `min_saddle_prominence`). Seed-combiner soft failures report
  `connectivity_factor` / distance scales.
- Surface-cluster NEB no longer disables MIC for tiny moiety unwraps:
  `unwrap_breaks_mic` keeps `mic=True` unless the unwrap exceeds half the
  in-plane cell (sub-Å bonded polishes previously forced Cartesian
  interpolation and produced 80–160 eV IDPP junk on Pt5/graphite).
- `surface_cluster` presets disable `neb_surface_lattice_rotation` (Kabsch
  lattice rotation drifted island registry by several eV) and raise
  `neb_max_spurious_barrier` to 12.0 eV so metal-deposit IDPP false
  positives (~11 eV) can still reach a converged CI-NEB band.
- Kaggle GPU CI (full mode) is green again:
  - `test_parallel_neb_relax_batch_keeps_distinct_ir4_interiors` relies on the
    production ``perturb_sigma`` knob (crossed regular-tetrahedron labeling is
    no longer a distinct pair after canonical endpoint alignment).
  - The GO+TS example matrix carries an explicit ``pytest.mark.timeout(5400)``
    so heavy bare-surface cases stay under the Kaggle kernel cap.

### Added

- Degenerate NEB paths are rejected before optimization:
  ``validate_initial_neb_path`` enforces a minimum aligned endpoint mobile
  displacement (``MIN_NEB_ENDPOINT_DISPLACEMENT_A = 0.30`` Å, all system
  types). Endpoints closer than this are the same minimum up to
  permutation/symmetry; their bands have zero length and previously burned
  full NEB step budgets before being discarded as "converged but no usable
  TS".
- **Block-aware, component-weighted structure uniqueness.** De-duplication
  partitions mobile atoms into role blocks — `mobile_slab` / `deposit` /
  `adsorbate` — with per-role weights and cross-block element-pair distance
  terms so binding geometry (adsorbate registry, deposit–support contact) is
  visible to the comparator.
  - New knobs on `ga` / `bh`: `comparator_component_weights` and
    `comparator_cross_weight`. An explicit `comparator_n_top` still forces the
    legacy trailing-window comparison.
  - Type-aware defaults: `surface` / `surface_adsorbate` keep full weight on
    mobile top layers; `surface_cluster*` with relaxed support includes those
    layers at weight `0.2` (`0` restores the old exclusion).
  - Same geometry drives GA/BH dedupe, end-of-campaign `filter_unique_minima`,
    diversity-fitness scoring, and TS minima pre-pair filtering + saddle
    clustering.
- `tag_ts_in_db` is settable via `ts_params` (boolean, default `True`) and
  flows through to the TS runner.
- Strict `ts_params` key validation: unknown keys are rejected up front with an
  error listing the offending and expected keys (mirrors GO behavior).
- `DEFAULT_FMAX_THRESHOLD` constant replaces duplicated `0.05` literals;
  dead `DEFAULT_PAIR_COR_CUM_DIFF` constant removed.
- Monthly Modal H100 GPU CI workflow for full CUDA suites.

### Changed

- **NEB adsorbate interpolation rigidity and ranking.** Rigid-pose agreement
  uses a dedicated 0.05 Å cutoff (`NEB_RIGID_FRAGMENT_TOLERANCE_A`), separate
  from the 0.5 Å FixBondLengths stretch diagnostic. Agreeing
  `FixBondLengths` components with a metal support are rebuilt about a
  binding-site anchor (no center-of-mass chord through the cluster). Fragment
  anchors use `min(max(d_reactant, d_product))`. Adsorbate IDPP screens prefer
  the simplest robust-interior barrier (ascending prominence) within the NEB
  budget. Bare-surface pre-screens use a 0.5 Å clash floor and the shared
  8.0 eV spurious-barrier cap.
- **Surface NEB alignment shared with GO final write.** MIC-aware matching,
  collective lattice shifts, and optional lattice rotation score only real slab
  symmetries; GO slab final-write routes through the same entry point so
  positions stay consistent with TS endpoints.
- **Default uniqueness energy tolerance raised to 0.05 eV**
  (`DEFAULT_ENERGY_TOLERANCE`). Independently relaxed copies of the same
  isomer often differ by tens of meV at the default `fmax` of 0.05 eV/Å; the
  previous 0.02 eV gate left near-copies as "unique". Geometry gates are
  unchanged. Applies to GO `energy_tolerance` and TS
  `minima_energy_tolerance` / `ts_energy_tolerance`.
- **Tighter default uniqueness gates for supported clusters**
  (`surface_cluster`, `surface_cluster_adsorbate`): defaults move from
  `comparator_tol=0.015` / `comparator_pair_cor_max=0.7 Å` to `0.010` /
  `0.45 Å` in GO and in TS pre-pair minima filtering. Explicit user values
  always win.
- **TorchSim relaxer default dtype is `float32`** when unset (matching
  presets). Pass `torch.float64` for ASE MACE wrapper parity at higher cost.
- Geometric prefilter before expensive relax; skip redundant force evaluations
  and pairwise geometry work where results are already cached (including IDPP
  band reuse into NEB).
- Trusted deposition / stamp / fragment paths fail loud instead of silent
  skip; BH keeps legacy DB rows with unset `ga_eligible` (default True) while
  GA population loading treats unset as False.
- **Bounded genetic-operator retries cut parallel offspring walltime.** Batch
  offspring generation waits on the slowest job, so unbounded inner retry
  loops dominated generation time whenever a parent was hopeless (dense,
  clashing) rather than merely unlucky:
  - `CutAndSplicePairing` fixed-cell crossover now runs a small number of
    jittered passes (new `fixed_cell_max_passes`, default `3`) over the ranked
    cut set instead of re-walking identical geometry up to
    `max_pairing_attempts` times; later passes offset each cut point along its
    normal by up to ±25 % of the parent span and re-rank by balance score.
    Variable-cell pairing is unchanged.
  - `RattleMutation` / `AnisotropicRattleMutation` accept a `patience`
    (default `60`): once the strength/scale schedule has annealed to its
    lowest tier, they give up after that many consecutive failed attempts
    instead of always burning the full 1000-attempt budget. Both now track
    `last_attempt_count`.
  - `PermutationMutation` applies swap pairs incrementally: candidate pairs
    are shuffled once, clash-inducing swaps are reverted and skipped, and the
    mutation fails only when no pair can be applied. Dense alloys no longer
    redraw the entire swap set up to 1000 times.
- **Weight-table hygiene.** Gas-cluster alloy/pure tables no longer list
  surface-only keys (`mirror`, `in_plane_slide`) whose mass was silently
  dropped during selector mapping — effective selection probabilities are
  unchanged, but tables now state the truth. `update_mutation_weights` warns
  about any weight key that resolves to no registered operator (new
  `unmatched_operator_weight_keys` helper), so typos and stale entries fail
  loudly in tests instead of skewing selection silently at runtime.
- **Stagnation boost covers permutations.** `_apply_stagnation_boost` now also
  lifts `permutation` (×1.10): order-disorder swaps are prime stagnation
  escapers for alloy searches.
- **Offspring attempt accounting.** Empty `population.get_two_candidates()`
  selections no longer consume the adaptive per-generation attempt budget; a
  sustained run of them (≥ `max(20, 2·n_offspring)`) ends the generation early
  with a warning instead of spinning.
- **Mutation observability.** Offspring workers report `mutation_requested`
  alongside `mutation_applied`; both aggregate into
  `counters.offspring_mutations_requested` / `.applied` in the timing payload.
- **Exception-handling consistency pass.** Atomic JSON writers
  (`metadata.run_dir`, TS metadata) now raise `SCGOFileError` on I/O failure so
  the existing campaign-boundary catches are live; worker-failure aggregates
  chain their first underlying exception (`surface.deposition`,
  `database.sync`); missing TorchSim backends raise `SCGONotImplementedError`
  (matching the UMA/UPET helpers) instead of `ImportError`;
  `DatabaseSetupError` is exported from `scgo.database`; version probes in
  `calculators.torchsim_helpers` catch specific exceptions instead of bare
  `Exception`.
- **Logging consistency pass.** All log calls use lazy %-style formatting;
  NEB non-convergence warnings are no longer hidden below verbosity 2; the
  unused `log_v` helper was removed (use `log_debug_v` / `log_info_v` /
  `log_warning_v`).
- Metal cores are rejected on slab-search adsorbate types
  (`validate_adsorbate_definition`): the slab top layers *are* the search core;
  pass adsorbates only.
- The `run_trials` final structural gate and the basin-hopping inline gates now
  pass the frozen bottom-layer prefix (`n_slab_deposit`) for slab-search types,
  so a detached/migrated search-mobile sheet is rejected exactly like at GA
  storage time.
- Shared default specifications: `default_energy_gap_threshold(has_adsorbate)`
  single-sources the `0.75`/`2.0` pair-gap rule, `TS_POSTPROCESS_DEFAULTS`
  single-sources the TS dedupe/tolerance defaults, `TS_NEB_FMAX` is the public
  shared NEB force tolerance, and one parameterized
  `_attach_torchsim_relaxer` builder replaces the three per-calculator
  relaxer builders.

### Removed

- `NebRunConfig.binding_penetration_tolerance_a` field: the value still flows
  via the explicit function argument into the post-NEB surface geometry gate;
  the never-read dataclass field is gone.

## 0.8.0

### Added

- Core-fingerprint adsorbate TS pair selection with tunable soft-rank gates
  (`pair_core_rms_max`, `pair_score_gap_*`, `pair_score_w_*`, …); gas/surface
  cores share the fingerprint + Kabsch overlay used for NEB endpoint prep.
- Grouped NEB pair outcome summaries at default verbosity (per-pair detail at
  verbosity ≥ 2).
- Run `verbosity` threaded end-to-end through GO/TS/logging helpers;
  `infer_verbosity` removed.
- TorchSim Model Memory Estimation / autobatcher probe prints collapsed to a
  one-line INFO scaler summary.
- GO-only ORR example: `examples/example_pt5_orr_defected_graphite.py` (bare
  Pt5 then O/OH/OOH on monovacancy graphite via `run_go`).
- `connectivity_factor` and `structure_connectivity_factor` accept a float or a
  dict of per-element and/or per-pair multipliers (`"Pt-C"` or `("Pt", "C")`;
  pair entries override element-derived thresholds; missing keys fall back to
  `1.4`). See :mod:`scgo.system_types.connectivity_factor`.
- Single top-level `n_jobs` CPU-parallelism knob. It defaults to `1`
  (sequential) in `get_default_params()` and, when set (e.g. `-2` = all but one
  CPU, `-1` = all CPUs, or a positive count), scales every CPU-bound stage at
  once: GA population initialization, GA offspring construction, and post-GO
  Hessian/force validation. The per-stage keys
  (`optimizer_params["ga"]["n_jobs_population_init"]`,
  `optimizer_params["ga"]["n_jobs_offspring"]`, and `validation_n_jobs`) remain
  valid overrides: `None` inherits the top-level `n_jobs`, an explicit value
  wins for that stage only. The shared worker-count helper
  :func:`scgo.utils.parallel_workers.resolve_n_jobs_for_tasks` now caps every
  pool at the number of tasks and floors at one.
- Graphene/graphite vacancy presets and defect-biased nanoparticle placement
  (`make_defected_graphite_*`, `make_n_doped_*`, `build_monovacancy_graphene_slab`,
  `defect_bias_probability`). `make_defected_graphite_surface_config` wires
  `defect_bias_probability` (default `0.5` when omitted).
- Named HOPG 5×5 × 3-layer graphite helpers:
  `make_hopg_5x5_graphite_surface_config`,
  `make_hopg_5x5_defected_graphite_surface_config`,
  `build_hopg_5x5_graphite_slab`, and `build_hopg_5x5_defected_graphite_slab`.
  Examples and the Kaggle GPU example matrix use these so slab geometry stays
  pinned to the 150-atom HOPG_5-5_3-layers footprint.
- Planar slab layers (graphene / graphite top) now expose hollow (`facet`)
  adsorption sites computed from the in-plane Voronoi diagram, in addition to
  the existing on-top (`vertex`) and bridge (`edge`) sites. A
  position/axis/PBC-keyed cache (`get_or_compute_planar_layer_site_candidates`,
  cleared by `clear_surface_site_cache`) keeps deposition at one Voronoi build
  per slab geometry.
- `run_go_campaign` now accepts `calculator_for_global_optimization`: pass a
  pre-warmed ASE/MLIP calculator to reuse it across every composition and avoid
  reloading the model per campaign. The campaign only builds its own calculator
  when the argument is omitted, and never tears down a caller-owned calculator.
  The new keyword sits immediately after `output_dir`, so purely positional calls
  that pass arguments past `output_dir` shift by one position (in-repo callers
  already use keyword arguments, so no change is required there).
- Adsorbate tag-partition validation at the minimum-structure gate for
  `*_adsorbate` system types.
- Configurable geometric thresholds exposed in TS defaults:
  `binding_penetration_tolerance_a`, `layer_cluster_threshold_ang`, and
  `neb_interpolation_bond_tolerance_a` (post-interpolation FixBondLengths
  diagnostic warns, never raises).
- Three user-facing transition-state pre-screen parameters, applied per system
  type via the TS presets and `run_transition_state_search` defaults:
  `neb_prescreen_clash_distance`, `min_saddle_prominence`, and
  `neb_max_spurious_barrier`. Bare gas uses the looser defaults `1.0` / `0.10` /
  `8.0`; surface and adsorbate use `0.7` / `0.40` / `8.0`.
- `parallel_neb_max_batch_atoms` TS parameter (`6000` gas / `4000` surface): when
  `parallel_neb_max_bands` is `None`, parallel NEB bands are greedily binned so
  each fused force batch stays within this atom budget.
- Low-effort UMA/UPET/TorchSim GA + TS presets for examples and Kaggle CI.
- `default_calculator_kwargs(calculator)` returns a fresh default
  `calculator_kwargs` dict for MACE / UMA / UPET (empty for EMT and unknown
  names).
- `DEFAULT_TS_PAIR_COR_MAX` (`0.1` Å) for TS pair near-dupe gating, distinct
  from GO uniqueness (`DEFAULT_PAIR_COR_MAX` = `0.7` Å).
- NEB resume: `run_transition_state_search(run_id=...)` skips pairs whose
  `neb_{pair_id}_metadata.json` already has `status="success"`,
  `neb_converged=true`, and a readable `ts_{pair_id}.xyz`
  (`load_completed_neb_result`). Run-dir `metadata.json` and NEB metadata are
  written via temp + `os.replace`.
- `torch_load_weights_only_false()` context manager scopes the MACE/e3nn
  `torch.load(..., weights_only=False)` shim (import + checkpoint load only).
- `default_params_top_level_keys()` returns a cached frozenset of default
  top-level GO keys so allowlist checks avoid a full `get_default_params()`
  deepcopy per run.

### Changed

- GA offspring job payloads can ship mobile-only atoms for slab runs and
  reconstruct full slab+mobile frames inside workers, reducing per-job
  serialization without changing pairing/mutation semantics.
- GA population uniqueness bookkeeping now tracks rediscovery counts during
  O(population)-time in-search checks (instead of rescanning full history),
  preserving `looks_like` penalty behavior while avoiding O(history) updates.
- GO uniqueness is energy **and** mobile geometry on every optimizer path; GA
  in-search no longer ORs ASE comparators. Shared knobs on ``simple`` / ``bh`` /
  ``ga``; see ``docs/source/uniqueness.rst``. TS pair gating and final
  unique-TS clustering share ``similarity_*`` and ``ts_energy_tolerance``.
- TorchInductor ``filelock`` acquire/release DEBUG spam is captured during
  ``configure_logging`` and collapsed into one INFO summary
  (``TorchInductor: N compile-cache lock event(s)``) when any events occurred;
  drained from TorchSim relax calls and at GA completion.
- GA post-relax ineligible INFO lines now include compact reason rollups
  (e.g. ``2 ineligible (disconnectedx2)``), matching NEB skip-summary style.
- Linear and planar clusters (for example Co₄ remnants after shrinking oversized
  magic-number templates) are classified with PCA before scipy's 3D ConvexHull.
  Degenerate Qhull failures no longer dump ``QH6154`` diagnostics; vertices,
  adsorbate sites, and hull-based growth fall back to endpoints / 2D hull /
  out-of-plane placement. Template shrink still requires a 3D hull; linear
  finished templates are discarded.
- `run_trials` final structural gate now honors top-level `connectivity_factor`
  (same precedence as algorithm and TS gates: explicit →
  `ClusterAdsorbateConfig.structure_connectivity_factor` →
  `SurfaceSystemConfig.structure_connectivity_factor` → `1.4`). Previously the
  dump-time gate resolved only from config fallbacks, so
  `go_params["connectivity_factor"]` did not affect it.
- Connectivity / clash validation hot paths specialize by factor kind (global /
  element / pair / mixed): vectorized threshold matrices, shared distance
  matrices for clash+connectivity diagnostics, nearest-neighbor-only slab
  contact thresholds, and cross-set adsorbate-fragment thresholds. The same
  resolved `connectivity_factor` (plus `cluster_adsorbate_config` fallback) is
  threaded through GA storage, BH/simple/TS entry points, and surface gates.
- Split `scgo.system_types` into a package (`policy`, `composition`,
  `validation`, `params`). Public import path unchanged.
- Run identity (`system_type`, `surface_config`, adsorbate context) is resolved
  once onto the run context / top-level `go_params` instead of being copied into
  every `optimizer_params` slot. Defaults and TorchSim / low-effort builders no
  longer embed `system_type` or `surface_config` in `simple` / `bh` / `ga` slots.
- `AdsorbateDefinition` is now a frozen dataclass (was a `TypedDict`). Call sites
  use attributes; boundary values may still be plain dicts and are coerced via
  `as_adsorbate_definition` / `AdsorbateDefinition.from_dict`.
- The NEB energy-profile pre-screen (`validate_initial_neb_energy_profile`) is
  gated on `max_endpoint_mismatch`: it runs only when `max_endpoint_mismatch` is
  set. Bare `gas_cluster` (which leaves `max_endpoint_mismatch=None`) skips the
  energy-profile screen, while the interior-image clash check
  (`validate_initial_neb_path`) remains universal across all system types.
- Surface TS presets enable `max_endpoint_mismatch=1.25` (was unset).
- TorchSim native autobatcher / OOM re-probe behavior hardened for GPU runs.
- MLIP extras require ``torch-sim-atomistic==0.6.1`` (MACE extra also pins
  ``nvalchemi-toolkit-ops[torch]==0.4.1``; UMA extra needs
  ``fairchem-core>=2.20.0``).
- Timing payloads require a `kind` discriminator
  (`timing_report.relax_seconds_from_timings`).
- `import scgo` no longer sets `PYTORCH_CUDA_ALLOC_CONF` at import time; call
  `scgo.configure()` (or any `run_*` entry point, which calls it) to apply the
  allocator setting.
- Consolidated duplicated template/initialization logic into the shared
  `scgo/initialization` helpers. Behavior-preserving; no public API or default
  changed.
- `_LOW_EFFORT_NEB_FLOOR_BARE` and `_LOW_EFFORT_NEB_FLOOR_ADSORBATE` collapsed
  into a single `_LOW_EFFORT_NEB_FLOOR` (both were `1000`).
- `_write_relaxed_candidate`'s constraint-index-derivation fallback now catches
  only expected validation/lookup errors; fatal errors such as `MemoryError` /
  `RecursionError` propagate.
- Untagged gas-cluster mirror mutation is omitted (isometry); surface mirror
  uses `surface_normal_axis` and re-anchors the mobile region to the slab.
- Per-pair parallel NEB `timings_s` keys renamed to `total_wall_avg_s` /
  `neb_optimization_avg_s` / `cpu_non_relax_avg_s` (no `neb_optimization_s`
  alias).
- Connectivity validation consolidated into `validate_connectivity_policy`; bare
  `gas_cluster` is now connectivity-checked.
- Parallel NEB atom-budget batching, force double-count fix, and cell+PBC image
  dedupe.
- CI marker contract tightened; PR matrix shrinks UMA/UPET to fast-only; Kaggle
  GPU supports `mode=smoke` (default/weekly) and `mode=full` (manual).
- Changing `calculator` vs GO defaults (or vs inherited GO settings in
  `initialize_ts_params`) replaces `calculator_kwargs` wholesale instead of
  nested-merging backend keys (e.g. UMA `task_name` no longer leaks into MACE).
- BH/GA slot `diversity_max_references` / `diversity_update_interval` default
  to `None` (inherit top-level). `get_diversity_params` stamps both top-level
  and slots.
- TorchSim GA attach uses `max_steps=None`; the GA assigns `relaxer.max_steps`
  from `niter_local_relaxation` at run time.
- Low-effort UMA/UPET builders attach the TorchSim relaxer after `model_name` /
  `version` / `task_name` and set top-level `n_jobs=1`.
- `resolve_run_id_from_db_path` returns `None` (callers skip the database)
  instead of falling back to the filename basename.
- Top-level `surface_config` in `go_params` / `ts_params` is enough when the
  run argument is omitted (must still agree when both are set).
- Parallel NEB persists each finished chunk immediately; energy-screen forces
  are reused at step 0 instead of a second `relax_batch`. Serial NEB runs the
  full-band single-point only when the energy-profile gate is enabled.
- Basin-hopping default `temperature` is now `1.0` eV (ASE-style Metropolis
  energy scale), not `500 * k_B`. `get_high_energy_params()` uses `2.0` eV.
  Optimizer startup logs print the eV scale only (no misleading Kelvin).
- GA mutation operators are stamped with the run-resolved `connectivity_factor`
  and mobile-connectivity gates honor it (was hard-coded module default).
- MACE `torch.load` patch is no longer process-wide; TorchSim MACE model load
  uses the same scoped context manager.
- TorchSim sticky-max_metric / CUDA-OOM retry paths share
  `_run_with_max_metric_retry` for single-point and relax.
- Sorted-distance fingerprint cache uses a cheap geometry dirty token before
  falling back to byte hashing; `filter_unique_minima` annotates `raw_score`
  only on unique survivors.
- `InitDiagnosticsCollector.emit_summary` clears accumulated records after
  copying; batch init always resets the collector when diagnostics are on.
- `attach_fix_bond_lengths` replaces any prior `FixBondLengths` instead of
  stacking duplicates; rigid adsorbate restore sets positions with
  `apply_constraint=False`.
- Seed clash checks and `steric_deficit` are vectorized (`cdist` /
  BLMIN matrix); slab-search config rebuild uses `dataclasses.replace`.
- Hierarchical surface deposition uses one inner placement attempt per outer
  retry (avoids nested attempt explosion).
- `ConnectivityFactorInput` accepts `numbers.Real` (including NumPy scalars).
- `run_go_ts_campaign` derives a reproducible per-composition sub-seed (same
  pattern as `run_go_campaign`).
- Seed-sampling “tried positions” tracking uses stable position hashes
  (`_get_positions_hash`) instead of `hash(...tobytes())`.
- Shared `emit_timing_data`: append to `timing_collector` when set; write
  `timing.json` when `write_timing_json` is true. BH collectors are populated
  independent of the write flag; GA writes `output_dir/timing.json` even when a
  collector is also set.
- Fragment reposition mutation uses a capped placement budget
  (`min(max(attempts * 3, 80), 400)`) and one pass over `(ca, relaxed)` instead
  of up to 16 nested retries.
- Graphite slab `vacuum` is total normal padding for all layer counts
  (`cell_z = (layers - 1) * 3.35 + vacuum`, stack centered).
- Graphite and graphene preset defaults now match the HOPG 5×5 × 3-layer slab
  (150 C atoms, ~12.3 Å hexagonal in-plane vectors, 30 Å total vacuum /
  ~36.7 Å cell height). Previous defaults were graphite 5 layers × 4×4 with
  12 Å vacuum and graphene 6×6 with an 18 Å cell. Call the generic
  `make_*_surface_config` builders with explicit `slab_layers` /
  `slab_repeat_xy` / `nx` / `ny` to recover a smaller cell.

### Fixed

- ``prepare_neb_endpoints`` passes full-slab ``n_slab`` plus
  ``n_slab_deposit=n_fixed`` for slab-search systems (NEB ``n_slab`` alone is the
  frozen prefix). Without that, empty-core ``surface_adsorbate`` NEBs failed with
  ``adsorbate_fragment_lengths must sum to mobile adsorbate length``.
- After loading minima, slab-search adsorbate runs infer ``n_core_mobile`` as the
  searchable top-layer atom count so NEB layout is ``[fixed | top | adsorbate]``.
- ``surface_cluster`` / bare ``surface`` TS presets allow temporary mobile
  fragmentation on NEB paths (``allow_cluster_fragmentation=True``), widen the
  endpoint-displacement gate for supported clusters (``2.5`` Å), and use a
  softer clash / higher spurious-barrier floor for bare-slab vacancy hops.
- ``_adsorbate_max_displacement`` accepts ``n_adsorbate`` so surface-adsorbate
  slab searches measure OH/site hops on the trailing adsorbate block only
  (not the whole searchable top layer). Without that, every N-doped OH pair
  failed the ``max_endpoint_mismatch`` hard gate.
- DB discovery no longer rejects slab+mobile TS loads when run-dir metadata
  stores a mobile-only formula (e.g. ``Pt5`` vs ``C150Pt5``); atom composition
  is checked instead of treating the metadata formula as an exclusive gate.
- ``surface_adsorbate`` ``max_endpoint_mismatch`` default is ``3.0`` Å (was
  shared ``1.5`` with cluster+adsorbate). Pair selection gates that type on
  adsorbate Cartesian hop, and graphite hollow/bridge site hops are ~2.5 Å, so
  the old gate rejected every candidate pair in the N-doped OH example.
- `run_go_ts_campaign` / `run_ts_campaign` / `run_go_campaign` resolve
  top-level ``params['surface_config']`` the same way as single-run APIs, and
  allow empty compositions when ``system_type`` is a slab search target.
- NEB resume only skips pairs with ``status=success``, ``neb_converged=true``,
  and a readable ``ts_*.xyz``; missing ``neb_converged`` is treated as not
  resume-ready. Surface geometry demotions rewrite pair metadata so stale
  success cannot be resumed. Parallel finalize clears ``neb_converged`` when
  status is failed.
- Surface crossover clash checks now use cached slab-image distance screening
  plus mobile-only no-copy clash helpers in `CutAndSplicePairing`, keeping
  acceptance logic equivalent to ASE-GA while reducing inner-loop overhead.
- `Population.update(new_cand=...)` now supports in-memory relaxed batches
  (including empty batches), filters by run-id and GA eligibility, syncs
  `already_returned`, and avoids redundant DB round-trips.
- Gas-phase TS pair selection and NEB endpoint prep share one core overlay:
  fingerprint correspondence, Kabsch (translation-only for a single core atom),
  spatial rematch in the overlaid frame, then re-Kabsch. That rematch recovers
  proper labels when fingerprint Hungarian assigns a reflected correspondence
  on near-symmetric cores (e.g. Pt5 TBP equatorials), so Cartesian RMS can
  fall below ``pair_core_rms_max``. The same overlay runs for bare
  ``gas_cluster`` NEB, not only adsorbate blocks. Adsorbate matching runs after
  the overlay. Slab cores stay in the surface lab frame.
- Surface PBC alignment is used only for a slab prefix or slab-like 2D
  periodicity. Gas vacuum boxes with ``pbc=True`` and ``n_slab == 0`` still
  3D-Kabsch.
- ``update_mutation_weights`` always maps operator names through
  ``_effective_operator_weight``, so partitioned ``in_plane_slide`` /
  ``_core`` / ``_ads`` variants share the table budget 70/15/15 instead of
  giving the unscoped slide the full mass on top of the scoped variants.
- ``FragmentRepositionMutation`` forwards the run-stamped ``connectivity_factor``
  into its mobile connectivity gate (e.g. ``Pt-C: 1.8`` on graphite).
- ``MirrorMutation`` steric-best rescue reanchors the mobile region to the slab
  before clash/connectivity checks, matching the main ranked-candidate loop.

- GA default mutation weights are keyed by ``system_type`` (not whole-composition
  element counts), so adsorbate runs no longer inflate rattle/overlap with unused
  ``permutation``/``shell_swap`` mass. ``fragment_reposition``, ``in_plane_slide``,
  and ``in_plane_rotate`` have first-class weights; surface adsorbate runs register
  ``fragment_reposition`` and whole-mobile orientation operators.
- Adsorbate crossover mixes tag-rigid fragments from either parent for
  ``*_cluster_adsorbate`` types; ``surface_adsorbate`` keeps the mobile slab on
  parent 0 while adsorbate fragments mix.

- Tagged ``flattening_ads`` / ``flattening_core`` keep the subset atom that
  contacts the leftover mobile atoms fixed, so flattening around the subset COM
  cannot pull a barely-connected adsorbate off the core.
- ``MirrorMutation`` no longer returns the steric-best core reflection when that
  geometry disconnects the adsorbate; clash, identity, and connectivity are
  checked across the ranked plane set before accepting a candidate.
- ``FragmentRepositionMutation`` no longer reanchors the whole mobile region to
  the slab: the core is not moved, and that reanchor lifted the core off the
  surface whenever the fragment became the lowest atom.
- GA batch writers reset eligible/ineligible counters at the start of each
  ``database_retry`` attempt so a mid-batch SQLite lock rollback cannot
  double-count outcomes relative to ``ga_eligible`` tags in the database.
- Database retry logging is unified: ``retry_transaction`` delegates to
  ``database_retry``; attempt/recovery lines use %-style messages at DEBUG
  (WARNING only for connection-open via ``retry_on_lock``); final failure
  remains ERROR.
- UMA/UPET CPU CI no longer errors collecting ``test_mace_torch_load_patch``:
  ``mace_helpers`` imports ``mace`` at module load, so the test is now marked
  ``requires_mace`` and imports the helper inside the test (``pytest -m`` still
  imports unmarked modules during collection).
- Bare TS system types no longer oversample pair selection when
  ``max_endpoint_mismatch`` is set; ``resolve_ts_pair_select_cap`` oversamples
  only for adsorbates (IDPP re-rank), and the runner always truncates to
  ``max_pairs`` before NEB (fixes Pt5/graphite selecting 50 pairs at
  ``max_pairs=6``).
- `run_go` honors the single `n_jobs` knob for GA population init, offspring, and
  validation.
- GA TorchSim relaxed DB rows and TS result JSON now persist `FixAtoms` /
  `FixBondLengths` (native ASE constraints plus index-list metadata tags).
- ASE `FixBondLengths` are honored during batched TorchSim relaxation via
  `scgo.calculators.torchsim_constraints.TorchSimFixBondLengths`.
- `TorchSimFixBondLengths.to(device)` no longer routes CUDA tensors through
  `np.asarray` (which raised during torch-sim `initialize_state` / state moves
  for adsorbate runs with frozen bond lengths). Pair indices are also packed on
  InFlight pop so remaining bonds stay valid after systems leave the batch.
- Low-level `scgo()` and TS campaign path keys coerce plain-dict
  `adsorbate_definition` values to `AdsorbateDefinition`; empty-core gas
  adsorbate GO again noops (`[]`).
- `run_trials` accepts `search_mobile_count` so slab-target dedupe uses the true
  trailing-mobile atom count instead of `len(composition)`.
- Kaggle runner falls back to the system Python interpreter when conda is absent
  and resolves the dataset mount path without a network fallback.
- `_prepare_atoms_for_metatomic_torchsim` zeroes only the lattice-vector *row*
  of each non-periodic cell direction (not the column), fixing partially-periodic
  slabs with `surface_normal_axis` 0/1.
- `is_true_minimum` derives vibration indices from `FixAtoms` and passes them to
  ASE `Vibrations(..., indices=...)` (ASE 3.22–3.28); all-fixed structures skip
  the Hessian check.
- Slab-search GA stays legal on layered crystals and frozen adsorbates.
- Silent TorchSim GPU degradation fixed: cached scaler reuse, real OOM retry,
  and stricter CI.
- Constrained TorchSim GPU GO no longer crashes when FIRE states still carry an
  autograd graph into the autobatcher split (``FixAtoms`` inplace on
  ``SplitWithSizes`` views). SCGO now requires ``torch-sim-atomistic==0.6.1``
  (upstream ``detach_state_graph`` in ``_chunked_apply``, #590) and detaches
  model outputs per TorchSim's ``ModelInterface`` contract so later InFlight
  pops stay safe. Constraint classes are unchanged.
- Parallel NEB no longer evaluates forces twice per step; `force_calls` is no
  longer double-counted; non-finite NEB forces mark the band failed.
- DB discovery no longer memoizes path lists (empty or non-empty); registry hits
  merge with a filesystem scan, and registration clears the process discovery
  singleton so same-process GO→TS reload sees the current ``ga_go.db``.
- e3nn `torch.load` `weights_only` protected at MACE import time (torch>=2.6).
- UMA/UPET CI no longer loads MACE; MLIP stacks detected by installed extra.
- SQLite connections closed on read paths (silences `ResourceWarning`).
- Corrected docstring of `validate_adsorbate_placement_feasibility` (raises
  `SCGOValidationError`, not `ValueError`).
- Low-effort NEB `neb_steps` floor raised to `1000` for bare system types so
  bands still converge for CI interior-TS assertions.
- GA generational-loop regression from the Phase 3 perf rewrite fixed.
- `setup_database(..., remove_existing=False)` no longer writes a second
  `simulation_cell=True` template row (ASE GA `assert len(rows) == 1`);
  a stored stoichiometry that disagrees with `atoms_template` raises.
- Chunked DB streaming loads each id batch with one `WHERE id IN (...)`
  (falls back to per-id `get_atoms` if ASE's private row decoder is missing).
- GO/TS param copies no longer `deepcopy` TorchSim relaxers when injecting
  `surface_config`.
- TorchSim GA `_read_candidate_batch` uses indexed `relaxed` / `queued`
  filters instead of a full-table `select()` scan; dense BLMIN prefilter
  thresholds are cached by atomic-number set.
- Permutation mutation samples distinct swap pairs without replacement.
- Chunked DB streaming no longer prefills unused ASE row slots with empty
  JSON/`null` before column remapping.
- Near-surface deposition tilt azimuth is drawn independently of in-plane spin.
- Adsorption height sampling is truncated-uniform on
  `[h_min, min(h_max, connectivity_threshold)]` (no biased nest of min/max).
- Empty-core deposits run `validate_supported_cluster_deposit` instead of
  returning early.
- GA `_BLMIN_THRESH_CACHE` is cleared each generation so recycled `id(blmin)`
  values and empty prefilter dicts cannot keep stale thresholds.
- `_write_relaxed_candidate` copies the relaxed cell with `scale_atoms=False`
  before setting positions (avoids unintended fractional rescaling).

### Removed

- Identity keys (`system_type`, `surface_config`, `adsorbate_definition`,
  `adsorbate_fragment_template`, `cluster_adsorbate_config`) are rejected inside
  `optimizer_params` slots. Use run arguments and/or top-level `go_params` keys.
- Removed `scgo.calculators.vasp_helpers` / `orca_helpers`
  (`write_vasp_inputs`, `write_orca_inputs`).
- Removed `MemoryScalerCache` / `get_global_memory_scaler_cache` from
  `scgo.calculators` public lazy exports.
- Narrowed `scgo.database` public `__all__` (registry/stamp helpers no longer
  re-exported from the package root).
- Removed dead code paths and unused internal aliases/helpers left over from the
  initialization refactor. No other public API was affected.
- Removed the redundant final `unique_minima.sort(...)` in `filter_unique_minima`.
- Deleted `build_connectivity_graph` and related helpers from `ts_network`.
- Removed the convex-hull site-capacity heuristic (and `_proxy_core_from_symbols`)
  from `validate_adsorbate_placement_feasibility`.
- Dropped the no-op `ClusterAdsorbateConfig` rebuild in slab-fragment deposition.

### Documentation

- Documented TS pair-selection budget / adsorbate oversampling
  (``max_pairs`` vs ``resolve_ts_pair_select_cap``) under **Pair selection** in
  ``parameters.rst`` and ``validation_and_constraints.rst``.
- Documentation builds with zero Sphinx warnings under `nitpicky=True`.
- Documented `n_jobs`, vacancy / hollow sites, NEB energy-profile gating,
  `calculator_for_global_optimization`, and mirror-mutation omissions.
- Documented calculator-change kwargs replacement, TS vs GO pair-correlation
  caps, params-only `surface_config`, NEB pair resume, and database reuse.
- Documented BH `temperature` as a Metropolis energy scale in eV (default
  `1.0`; high-energy preset `2.0`), not a physical Kelvin temperature.
- Fixed documentation inaccuracies, normalized headings, and cleaned up
  cross-references.
- Plain-language glossary / mental-model cleanup (cluster/core, adsorbate,
  slab) across README and guides; surface guide notes defect-bias default.

## 0.7.0

### Added

- :mod:`scgo.metadata` package for structure tags, run-dir records, DB stamps,
  and output-JSON provenance (separate schemas under one namespace).

### Changed

- Structure tags live only in ASE ``key_value_pairs`` via ``set_tags`` /
  ``get_tag`` / ``get_tags`` / ``filter_by_tags``; remove the old
  ``atoms.info["metadata"]`` / ``provenance`` bags, ``add_metadata`` /
  ``get_metadata`` / ``update_metadata`` / ``filter_by_metadata``, and
  ``persist_provenance``.
- Move DB stamp helpers from ``scgo.database.schema`` to
  ``scgo.metadata.db_stamp`` (e.g. ``stamp_db``, ``is_scgo_db``,
  ``CURRENT_DB_SCHEMA_VERSION``); final-minima SQL tagging to
  ``scgo.metadata.persist``; run-dir tracking from ``utils.run_tracking`` to
  ``scgo.metadata.run_dir``; output-JSON provenance from ``utils.ts_provenance``
  to ``scgo.metadata.provenance``.
- ``simple`` optimizer writes ``simple_go.db`` (was incorrectly ``bh_go.db``);
  discovery still matches ``*.db``.
- Remove surface/cluster height cross-aliases (``height_*`` /
  ``adsorption_height_*``); each config keeps only its canonical names.
- Slim ``runner_api`` to the public run surface; tests patch definition modules.
- Per-shape ``generate_*`` template helpers are private; public API is
  ``generate_template_structure``.
- Import mutations from ``scgo.ase_ga_patches.mutations`` (``standardmutations``
  re-export removed).
- Candidate discovery prefers component path keys; packed ASE stems
  (e.g. ``H2O2Pt5_searches``) and pure-metal formulas still parse.
- Drop TorchSim ``max_steps=0`` warning/log filters (single-point uses
  ``ts.static``).
- Deduplicate UPET ``HAS_NVALCHEMIOPS`` disable into
  ``disable_metatomic_nvalchemiops``; extract UMA/UPET model-name infer helpers
  mirroring MACE; collapse ``retry_on_lock`` onto ``database_retry`` (drop
  unused ``PRESET_CONSERVATIVE``); DRY connection pragma apply; share
  ``_assign_penalty_energy`` in ``SCGODataConnection.add_relaxed_step``;
  simplify TorchSim step extraction; remove ASE Spacegroup deposition warmup.
- Drop package-level re-export of rigid adsorbate helpers (import from
  ``scgo.cluster_adsorbate.rigid``; avoids a ``system_types``/``surface`` cycle);
  drop duplicate GO ``rng`` validation and centralize seed fallback in
  ``_resolve_go_seed``; move TS defaults / ``SystemPolicy`` consistency checks
  into tests (no import-time assert); calculator registry uses
  ``functools.cache``.
- Kaggle GPU example suite shares stricter e2e artifact bars (run metadata,
  SCGO DB stamp) and requires TS candidates for cluster-bearing system types.

### Maintainer notes

- Temporary workarounds for upstream bugs (remove once fixed upstream):
  - TorchSim constraint device patch
    (``_patch_torchsim_constraint_device_mismatch``): 0.6.1 still does bare
    ``torch.isin`` with no CPU/CUDA ``atom_idx`` align in
    ``AtomConstraint.select_sub_constraint``.
  - TorchSim model-output detach (``_patch_torchsim_model_detach_outputs``):
    0.6.1 detaches in ``_chunked_apply`` but still ``pop``/splits InFlight
    states before detaching completed systems. Drop when upstream detaches
    before ``pop``.
  - ``HAS_NVALCHEMIOPS = False`` (``disable_metatomic_nvalchemiops``):
    metatomic-torchsim nvalchemiops CUDA NL still fails on non-cubic
    gas-phase cells; vesin path is the reliable fallback.
  - Kaggle/CI ``vesin==0.6.0`` force-install: ``metatomic-torchsim`` 0.1.4
    still declares ``vesin<0.6`` but needs ``NeighborList(skin=...)`` from
    0.6.0.
  - ``pytest.ini`` ``filterwarnings``: dependency noise (torch.jit / MACE /
    nvalchemiops alias / warp ``.grad`` / ASE EMT·NEB coincidences / e3nn);
    drop entries individually when upstream stops emitting them.
- Timing ``"trials"`` guard rejects legacy multi-trial ``timing.json`` shapes
  (intentional API protection, not an upstream workaround).
- ``select_structure_pairs(..., *, use_mic: bool)`` is required (no
  ``None``→``surface_aware`` default); pass ``use_mic=resolve_neb_mic(...)``.
- Low-level ``run_transition_state_search``: omitted ``energy_gap_threshold`` /
  ``neb_n_images`` / ``neb_climb`` resolve from TS presets (not the old
  hardcoded ``1.0`` / ``3`` / ``False``).
- ``scgo.runner_api`` no longer re-exports internals (``run_trials``,
  ``_run_go_trials``, etc.); import from definition modules.
- ``_run_go_trials`` / ``_run_go_campaign_compositions`` expect
  already-initialized params (``params_already_merged`` removed; merge lives
  in ``runner_params``).

## 0.6.5

### Added

- `build_torchsim_relaxer` factory for shared UMA → UPET → MACE TorchSim
  relaxer construction from a live calculator (GA). Presets still construct
  `TorchSimBatchRelaxer` directly when `model_kind` is already known.
- `validate_and_resolve_run_context` shared BH/GA preamble
  (policy, connectivity factor, fitness strategy).

### Changed

- Path-key resolution consolidated in `scgo.utils.path_keys.resolve_run_path_key`
  (importable from `runner_params`); GO/TS/minima search use the same helper.
- `run_go_campaign` result dict keys are always `path_key` (including failed
  compositions); gas-cluster keys still match the formula.
- GA `create_mutation_operators` uses a shared partitioned-mutation helper for
  flattening / breathing / in-plane slide core/_ads variants (names/weights unchanged).
- Drop unused aliases: `retry_with_backoff` (use `database_retry`),
  `assert_adsorption_height_in_bounds`, Kaggle `_install_scgo_mace`, and
  streaming `_relaxed_rows_where_clause`.
- QC polish: remove dead NEB helpers, deduplicate skip/endpoint/autobatcher paths,
  simplify GA early-stopping and CutAndSplice construction, trim trivial helper
  docstrings, document UPET model list in API docs.

### Fixed

- Bare `surface` / `surface_adsorbate` empty-core composition is accepted by
  `run_go` / `run_go_ts` / GA / TS (examples with `COMPOSITION=[]`).
- Slab-search TS uses fixed-bottom `n_slab` (not full slab length) so mobile
  top layers remain comparable.
- Adsorbate-only deposition on planar graphite: planar site fallback when the
  3D convex hull is empty, and skip whole-slab connectivity checks that reject
  van der Waals stacked layers.
- Penalty-energy path attaches a `SinglePointCalculator` so later energy/force
  reads do not hit a broken calculator.
- BH `_move_atoms`: single tag groups displace rigidly; empty movable sets log
  `Moved_atoms: none`; adsorbate-scaled moves no longer throttle core; single-
  atom descriptions are bracketed for ASE DB compatibility.
- `iter_databases_minima(max_structures=0)` yields nothing (`0` is not treated
  as unlimited).

### Maintainer notes

- Temporary workarounds for upstream bugs still in place at this release:
  TorchSim constraint device patch; `HAS_NVALCHEMIOPS = False`; Kaggle
  `vesin` force-install; `max_steps=0` warning filters;
  `standardmutations` re-export; `pytest.ini` filters. Timing `"trials"`
  guard is intentional API protection, not an upstream workaround.

## 0.6.4

### Added

- `surface` and `surface_adsorbate` system types: GA/BH search mobile
  top slab layers (bottom layers fixed), with optional adsorbates and no
  cluster core. Includes slab search partition helpers, defected/N-doped
  graphite presets, and examples.

### Changed

- On-disk path keys for searches, TS results, XYZ prefixes, and default
  campaign stems are component-aware: nanoparticle, each adsorbate fragment,
  then surface name (e.g. `Pt5_OH_OH_graphite`). Chemical composition
  matching still uses ASE-style formulas (`H2O2Pt5`).
- `SurfaceSystemConfig.name` (default `"slab"`) supplies the surface
  path-key segment; `make_graphite_surface_config` sets `name="graphite"`.

### Fixed

- Ruff import sorting / formatting leftovers from the surface-search merge
  so the GitHub Actions lint job passes on main.

## 0.6.3

### Fixed

- UPET/UMA TS preset tests expect `use_parallel_neb=True`, matching the
  0.6.2 default (fixes GitHub Actions UPET CI jobs).

## 0.6.2

### Changed

- NEB plumbing: serial and parallel runners share `NebRunConfig` and
  `prepare_neb_endpoints` (copy / FixAtoms / validate). Public
  `run_transition_state_search` kwargs are unchanged.
- BH surface post-relax framing is owned by `perform_local_relaxation`
  (`surface_mode` / `n_slab`); diversity scoring uses mobile composition.
  GA soft-fail storage validation wraps shared
  `canonicalize_and_validate_for_storage`.
- Structure MIC reads go through `resolve_structure_mic` /
  `resolve_neb_mic`. Pair selection takes explicit `use_mic` (scoring
  regime stays `surface_aware`). Empty-core adsorbate NEB dims use shared
  `resolve_neb_mobile_dims`.
- TS presets: `neb_fmax` / `torchsim_fmax` are shared at `0.20` for
  every system type; `use_parallel_neb=True` is the default everywhere
  (including the low-level `run_transition_state_search` signature).
  Surface types set `parallel_neb_max_bands=1` so large slab cells do not
  GPU-OOM; the parallel runner is still used, with bands chunked
  one-at-a-time (and CUDA cache cleared between chunks). Bare surface NEB
  step budget rises to `2000`. Supersedes the 0.6.1 surface-adsorbate
  `neb_fmax=0.25` / serial-NEB defaults. Removed unused
  `torchsim_batch_size` from TS presets (OOM safety is band concurrency).
- Adsorbate TS pair oversample is `min(max_pairs * 10, max(max_pairs, 50))`;
  pair selection reuses one structure comparator and avoids full Atoms
  slices for core-RMS.

### Fixed

- Parallel NEB refuses FIRE steps when band fmax is non-finite (e.g. ASE
  `improvedtangent` on a flat energy profile), marking the band failed
  instead of propagating NaN geometries.
- Unify structure MIC / surface-awareness across GO, GA, BH, and TS: Pure
  comparator honors `mic` literally under PBC; `SurfaceSystemConfig`
  defaults `comparator_use_mic=True` (GO/GA/BH via `resolve_structure_mic`).
  TS pair scoring uses `uses_surface` for the scoring regime and
  `resolve_neb_mic` (`neb_force_mic`) for geometry / minima dedupe — not
  the comparator knob. BH uses mobile `n_top` and skips COM recenter on
  surfaces; empty-core adsorbate enables blockwise NEB dims; core-RMS pair
  gate is permutation-invariant; GO final XYZ alignment forwards
  `n_core_mobile`.

## 0.6.1

### Fixed

- TorchSim NEB/TS single-point force evaluations now use `torch_sim.static`
  instead of `optimize(max_steps=0)`. The old path still took one FIRE step
  (wrong forces at displaced geometries) and spammed
  `All systems have reached the maximum number of steps: 0` via torch_sim's
  logger in production. Batched NEB spring/climb/tangent physics remain ASE's.
  Single-point calls default to `autobatcher=False` so TorchSim does not
  re-probe GPU memory on every NEB force evaluation.
- Parallel/serial TorchSim NEB finalize no longer fails with
  `The property "energy" is not available` after a final FIRE step: PES is
  refreshed at the final geometries, and energies are also cached in atoms
  metadata when attaching SinglePoint results.
- ASE `Atoms.copy()` shallow-shares nested `info` dicts; TorchSim
  single-points writing `raw_score` were corrupting minima reused by later
  NEB pairs (multi-eV bogus product energies). Endpoint/path copies now isolate
  nested metadata, and static result mapping uses `copy_atoms`.
- Surface-adsorbate NEBs no longer apply free in-plane Kabsch rotation (breaks
  adsorbate–slab registry). Cell remap / MIC remain on. Pre-NEB band checks
  reject aligned endpoint energy drift `> 0.5` eV vs canonical minima, and
  one-sided interior maxima with prominence `< 0.40` eV (slides that CI-NEB
  collapses to an endpoint).

### Changed

- Adsorbate TS presets (`gas_cluster_adsorbate` / `surface_cluster_adsorbate`)
  now use climbing NEB, spring `0.5`, `neb_steps=4000`, 7 images, a tighter
  `energy_gap_threshold` (`0.75` eV), and a hard `max_endpoint_mismatch`
  pair gate. Gas adsorbates use `neb_fmax=0.20` with `use_parallel_neb=True`;
  surface adsorbates use `neb_fmax=0.25` with serial NEB (avoids GPU OOM on
  large slab cells and matches attainable MLIP force convergence). Fragment-wise
  adsorbate matching, core-anchored endpoint alignment, and pre-NEB
  clash/discontinuity rejection improve path quality for multi-fragment
  adsorbates. Surface-adsorbate presets set
  `neb_surface_lattice_rotation=False`; pair selection also skips tiny
  adsorbate hops (`max_diff < 0.20` Å) that are usually barrierless slides.
- Parallel NEB no longer overwrites batch failures (e.g. CUDA OOM with
  `force_calls=0`) as `endpoint as TS` during finalize.
- Pre-NEB path/energy rejects in parallel NEB are recorded as `skipped`
  (consistent with structure-validation skips and the serial path), not
  `failed`.
- Provenance `scgo_version` now reads the in-tree version
  (`scgo._version`) so editable checkouts are not stuck on stale
  `dist-info` after a bump.
- Adsorbate NEBs reject IDPP bands with absurdly high barriers
  (`> 8` eV; likely discontinuous) before optimization, and use two-stage
  CI-NEB (relax without climb, then climb). Stage 2 always runs and keeps at
  least half the step budget.
- Parallel two-stage CI-NEB always runs the climb stage after no-climb
  relaxation when used, even if stage 1 already met `fmax`.
- Two-stage climb is skipped for endpoint-max / barrierless IDPP bands
  and for soft interior maxima (IDPP barrier `< 1.0` eV); climb starts
  immediately. A no-climb pre-relax was collapsing those MEPs so finalize
  reported `endpoint as TS` for adsorbate OH hops.
- Finalize rejects NEB results with barrier `> 8` eV (same discontinuous
  threshold as the pre-NEB IDPP energy gate).
- Adsorbate pair selection now prefers activated hops (moderate endpoint
  mismatch and core RMS) over near-isomer slides, oversamples candidates, and
  re-ranks by IDPP profile so NEB budgets favor robust interior maxima (and
  skip endpoint-max slides when any robust bands exist).
- TS minima deduplication for adsorbate systems uses core+adsorbate mobile
  count (matching GA `n_to_optimize`), not core-only length.

## 0.6.0

### Added

- UPET MLIP backend (`[upet]` extra) via metatomic-TorchSim, with CI matrix
  coverage alongside MACE and UMA, plus Kaggle GPU suites for MACE/UPET.
- Height aliases on surface and cluster-adsorbate configs: surface accepts
  `height_*` as aliases for `adsorption_height_*`; adsorbate configs accept
  `adsorption_height_*` as aliases for `height_*`. Conflicting values raise
  `SCGOValidationError`.
- Shared helpers: :mod:`scgo.calculators.torch_device`,
  :mod:`scgo.utils.config_aliases`, :mod:`scgo.utils.combine_atoms`.
- GO top-level parameter allowlist (including `validation_n_jobs`); unexpected
  keys raise `SCGOValidationError` with the expected set.

### Changed

- Split the large `runner_api` module into focused modules
  (`runner_composition`, `runner_params`, `runner_go`, `runner_ts`) while
  keeping the public `scgo.runner_api` / `scgo` import surface stable via
  re-exports (including names used by test monkeypatches).
- Split ASE GA `standardmutations` into
  :mod:`scgo.ase_ga_patches.mutations` (one module per family); the old import
  path remains a thin re-export.
- Unsupported Torch devices warn once and raise `SCGOValidationError` instead
  of silently falling back to CPU (MACE / UMA / UPET / TorchSim paths).
- `SCGOValidationError` no longer logs at ERROR on construction. Runner API
  entry points log validation failures at the prepare boundary; campaign and
  pair handlers catch `SCGOValidationError` and continue where appropriate.
- Top-level `surface_config` in `go_params` / `ts_params` is allowed and
  fanned into optimizer slots; only `system_type` remains rejected in params
  (use the run-function argument). Adsorbate placement knobs stay in
  `go_params`.
- Surface slab constraint attachment preserves non-`FixAtoms` constraints
  (e.g. `FixBondLength`). Multi-fragment hierarchical placement keeps sites
  on the original metal core.
- Parallel NEB skips re-evaluating endpoints after step 0 and uses a clearer
  max-atom force metric; force attachment requires forces.

### Fixed

- Restore auto GA scaling in the TorchSim preset.
- Align concurrent DB stress tests with production retry policy.
- Handle `SCGOValidationError` in growth, GA, and initialization fallbacks
  (and in GO campaign / TS pair error paths).

## 0.5.2

### Added

- Verbosity-level logging for GA runs with v1 phase headers and aggregated
  initialization/generation summaries, v2 per-individual detail. New
  :func:`~scgo.configure_logging` helper and
  :class:`~scgo.utils.phase_logging.InitDiagnosticsCollector` for batched
  initialization messages. Standardized %-style logging across runners and
  TS code paths.
- Typed parameter dicts: :class:`~scgo.system_types.GLOptimizerParams` and
  :class:`~scgo.system_types.TSParams` TypedDicts for GO and TS parameters,
  with :class:`~scgo.system_types.CalculatorKwargs` and
  :class:`~scgo.system_types.OptimizerSlotParams` for nested configuration.

### Changed

- Adsorbate/core partition reconciliation now routes through all runner paths
  via centralized `resolve_adsorbate_run_composition`, sharing the same
  core/adsorbate stripping logic across gas and surface runs, `run_go`,
  campaigns, GO+TS, and TS entry points.
- Simplified adsorbate/core reconciliation logic: use list-based stripping,
  drop redundant count checks, consolidate test coverage.
- Deduplicated candidate-discovery path filtering via shared path relevance
  helper, cleaning up parse/filter branches while preserving unparseable-path
  accounting.
- Hardened initialization fallback chains with coherent seed+growth behavior,
  magic-number tolerance for near templates, aligned radii usage in placement,
  and targeted logging/regression tests to prevent silent skips.
- Improved initialization logging: grouped seed-sampling failures into single
  INFO summaries with specific reasons; compact, consistently formatted placement
  error messages for large runs.
- Hardened database operations: production retries for reads, connection opens,
  structure extraction, and count queries via unified `retry_on_lock` /
  `database_retry` machinery; IMMEDIATE isolation for final-minima tagging;
  backoff on transient lock/I/O OperationalErrors; retry actual SQLite open
  during setup; log stamp failures instead of suppressing them.
- Aligned database retry logic: `database_retry` now only backs off on
  transient lock/I/O OperationalErrors, matching `retry_on_lock` and
  `retry_transaction`; shared retried `DataConnection` factory between
  `setup_database` and `get_connection`.
- Hardened composition parsing with explicit errors for empty and unknown
  symbols; expanded regression tests covering `HO2Ru9W2` adsorbate resolution
  and edge cases.
- Made compact formula parsing unambiguous: use ASE `Formula` with required
  chemical capitalization for multi-element strings; allow lowercase only for
  unambiguous single-element forms (`pt3`); reject ambiguous cases (`ho2`,
  `cu`, `pt3au`) with actionable errors; comma-separated symbols remain the
  fully unambiguous input format.
- Validation and configuration failures across SCGO now raise typed exceptions
  (`SCGOValidationError`, `SCGORuntimeError`, etc.) instead of bare
  `ValueError` / `RuntimeError`. Downstream code should catch
  `SCGOValidationError` (or `SCGOError`) rather than `ValueError`.
- `SCGOValidationError` is logged at ERROR when logging is configured
  (construct-time logging in 0.5.2; superseded in 0.6.0 by runner-boundary
  logging).
- Preset dicts are documented as `GLOptimizerParams` and `TSParams` TypedDicts;
  default GO params template is cached via `@cache`.

### Fixed

- MACE import on PyTorch 2.6+: patch `torch.load` before `mace`/e3nn import so
  checkpoint and constants loading no longer fails with `weights_only` unpickling errors.
- Fix lowercase compact formula parsing by normalizing all-lowercase strings
  (e.g., `pt3` → `Pt3`) before calling ASE `Formula`, preserving case-
  sensitive `HO2`-style formulas unchanged.
- Fix `parse_composition_arg` docstring for Sphinx `-W` builds by removing
  indented bullet continuation that docutils treated as invalid RST.
- Fix adsorbate/core partition reconciliation for oxide campaigns by deriving
  `core_symbols` from full mobile formulas when preset cores disagree,
  updating `adsorbate_definition` in place, and deep-copying preset definitions
  per campaign composition.
- SQLite connection handle leaks in database setup and configuration paths.

## 0.5.1

### Fixed

- ASE icosahedron/decahedron/octahedron templates for HCP elements by passing an
  explicit lattice constant (structures are still rescaled to covalent bond length).
- Compact formula parsing for hydrogen–oxide strings such as `HO2Ru9W2` (via ASE
  `Formula` instead of mis-reading `Ho` as holmium).
- Gas/surface adsorbate runs with a preset `adsorbate_definition`: reconcile
  campaign composition to `core_symbols + adsorbate_symbols` when counts match
  but symbol order differs, when only the core formula is supplied, or when the
  full mobile formula requires re-deriving `core_symbols` by stripping known
  `adsorbate_symbols` (oxide campaigns such as `HO2Ru9W2`). Applies to gas and
  surface adsorbate system types across all runner entry points.

### Changed

- Template discovery failures no longer emit per-attempt debug noise for expected
  ASE lattice-guess misses.

## 0.5.0

### Added

- Manual Kaggle GPU workflow for CUDA/MACE integration tests on T4 hardware.
- GPU example integration tests aligned with real example workloads.
- SQLite PRAGMA debug logging for easier HPC filesystem troubleshooting.

### Changed

- Refactored runner/database workflow to reduce repeated overhead and unify
  discovery, streaming, and candidate-loading paths.
- Fail-fast validation at API boundaries; reduced silent defensive fallbacks.
- Strengthened physics assertions, reproducibility checks, and CI strictness.
- Dual MACE/UMA CI matrix with marker-based test partitioning.
- Capped NumPy below 2.5 and aligned Kaggle GPU dependency installs with CI.
- Corrected algorithm selection docs: 3-atom adsorbate systems use GA, not BH.
- Docs version fallback now reads from `scgo.__version__` instead of a stale literal.

### Fixed

- SQLite connection handle leaks in `setup_database` and DB configuration paths.
- Concurrent SQLite write stress test stability in CI.
- Reference run provenance and streaming warning behavior.
- TorchSim warnings API usage and raw MACE model wrapping for `optimize()`.
- Kaggle runner resilience (conda detection, source tarball, log redaction, CUDA torch).
- Empty GA population crash and surface `run_go` e2e test stability.
- Cross-fragment adsorbate bonding rejection in integrity checks.
- Adsorption height checks and CI disk cleanup for UMA installs.

## 0.4.1

### Fixed

- Adsorbate partition overlap handling and `source_db_relpath` provenance fields.

### Documentation

- Minor documentation fixes following the 0.4.0 release.

## 0.4.0

### Changed

- Flattened GO runs to datetime-tagged `run_*` directories (removed `trial_*` layer).
- Run IDs and `metadata.json` timestamps now use UTC.
- Timing JSON (`timing.json`, `go_ts_timing.json`) includes structured provenance headers,
  `run_id`, and `timing_schema_version`.
- `go_ts_timing.json` links to per-run GO/TS timing files via `current_*_run_id` and
  `*_run_timing_relpath` fields.
- TS `results_summary.json` handles skipped pairs without KeyError.
- `get_provenance()` reads `provenance` and `key_value_pairs` in addition to `metadata`.
- Database discovery warns on unresolved `run_id` paths instead of silently skipping.

### Documentation

- Updated quickstart output layout, provenance fields, and timing schema.
- Corrected algorithm selection rules in `parameters.rst`.
