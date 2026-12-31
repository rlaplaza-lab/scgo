All Parameters
==============

This is the exhaustive reference for every knob. It lists all keys you can
set in ``params`` / ``go_params`` / ``ts_params`` and their defaults.

Read :doc:`/quickstart` for examples, :doc:`/uniqueness` for how duplicates
are removed, and :doc:`/validation_and_constraints` for which structures are
legal. Return here when you need a specific default or table. For preset
functions, see :doc:`/api/param_presets`.

.. contents::
   :local:
   :depth: 2
   :class: this-will-duplicate-information-and-it-is-still-useful-here

Parameter resolution
--------------------

All high-level ``run_*`` functions follow the same rule:

1. **Safe defaults:** pass ``params=None``, ``go_params=None``, or
   ``ts_params=None`` for full preset defaults.
2. **Partial overrides:** pass a dict with only the keys you want to change.
   Runners merge it with defaults before execution.
3. **Presets:** start from a builder in :doc:`/api/param_presets`, change what
   you need, then pass it to ``run_*``.

**Merge rules**

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Dict
     - Merge behavior
   * - ``params`` / ``go_params``
     - Deep-merge onto :func:`~scgo.param_presets.get_default_params` via
       :func:`~scgo.utils.run_helpers.initialize_params`. Nested dicts like
       ``optimizer_params["ga"]`` merge recursively. User keys win. If you
       change ``calculator`` from the MACE default, ``calculator_kwargs`` is
       replaced wholesale. It starts from the new calculator's defaults via
       :func:`~scgo.param_presets.default_calculator_kwargs`, then your keys
       are applied. MACE keys do not leak into EMT/UMA/UPET.
   * - ``ts_params``
     - Deep-merge onto :func:`~scgo.param_presets.get_ts_search_params` via
       :func:`~scgo.utils.run_helpers.initialize_ts_params`. Not merged with GO
       defaults. For ``run_go_ts*``, TS calculator settings follow the merged
       ``go_params`` unless ``ts_params`` sets ``calculator``. In that case
       ``calculator_kwargs`` is replaced wholesale.
   * - Forbidden in dicts
     - Do not put ``system_type`` at top level in ``go_params`` or
       ``ts_params``. Use the run ``system_type=`` argument. Also do not put
       identity keys (``system_type``, ``surface_config``,
       ``adsorbate_definition``, ``adsorbate_fragment_template``,
       ``cluster_adsorbate_config``, ``reference_core``) inside
       ``optimizer_params`` slots. Those slots hold only algorithm
       hyperparameters.
   * - Run kwargs
     - These belong on the ``run_*`` call: ``system_type``,
       ``surface_config``, ``adsorbates``, ``seed``, ``verbosity``,
       ``output_*``. A top-level ``surface_config`` or adsorbate key in
       ``go_params`` (or ``surface_config`` / ``cluster_adsorbate_config`` in
       ``ts_params``) is enough when the run argument is omitted. If both are
       set, they must agree.

With ``verbosity >= 1``, SCGO logs where defaults came from and which keys you
overrode. It then logs the resolved GO or TS settings. See :doc:`/api/utils`.

Verbosity levels (``run_*`` ``verbosity=`` argument):

.. list-table::
   :widths: 15 85
   :header-rows: 1

   * - Level
     - Behavior
   * - 0
     - Warnings and errors only; no progress bars
   * - 1
     - Normal operation: parameter merge logs, timing summaries, campaign
       progress, GA phase summaries, and one-line TorchSim / TorchInductor
       summaries when GPU probing or compile-cache locking ran
   * - 2
     - Per-individual GA and initialization detail; per-pair NEB detail;
       third-party loggers still suppressed in HPC mode
   * - 3
     - TRACE-level diagnostics (deepest SCGO logging)

Configure the root logger with :func:`~scgo.configure_logging`. Set
``SCGO_LOCAL_DEV=1`` for milder third-party log suppression during local
development (see :doc:`/installation`).

**Workflow**

.. code-block:: python

   from scgo import run_go_ts
   from scgo.param_presets import get_default_params, get_ts_search_params

   go_params = get_default_params()
   go_params["optimizer_params"]["ga"]["niter"] = 8

   ts_params = get_ts_search_params(system_type="gas_cluster")
   ts_params["max_pairs"] = 12

   summary = run_go_ts(
       "Pt5",
       go_params=go_params,
       ts_params=ts_params,
       system_type="gas_cluster",
       seed=7,
   )

GO Parameters
-------------

Passed as ``params`` or ``go_params`` to ``run_go``, ``run_go_campaign``, ``run_go_ts``, etc.

Most runs use the defaults. Change ``calculator`` / ``calculator_kwargs``
for a different MLIP, ``n_jobs`` for parallelism, or ``connectivity_factor``
to tune bonding. Uniqueness knobs are in :doc:`/uniqueness`. For the full
connectivity spec, see :doc:`/validation_and_constraints`.

**Algorithm selection**

Runners call :func:`~scgo.runner_api.select_scgo_minima_algorithm` automatically:

- ``gas_cluster`` only, ≤2 mobile atoms → ``simple`` (``simple_go.db``)
- 3 atoms, no adsorbate → Basin Hopping (``bh_go.db``)
- 3 atoms, adsorbate system types → Genetic Algorithm (``ga_go.db``)
- ≥4 atoms → Genetic Algorithm (``ga_go.db``)

**Top-Level:**

.. list-table::
   :widths: 25 10 65

   * - ``calculator``
     - ``"MACE"``
     - Calculator: ``"MACE"``, ``"UMA"``, ``"UPET"``, or ``"EMT"``
   * - ``calculator_kwargs``
     - ``{"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}``
     - Calculator options. Changing ``calculator`` replaces this dict with that
       calculator's defaults (:func:`~scgo.param_presets.default_calculator_kwargs`).
       ``dispersion_xc="r2scan"`` adds DFT-D3(BJ) on the MatPES r²SCAN MACE
       checkpoint, on both the ASE calculator and the TorchSim relaxer.
       ``dispersion_xc=None`` turns it off. Other MACE checkpoints reject
       ``"r2scan"``. The UMA preset is
       :data:`scgo.constants.DEFAULT_UMA_MODEL` with task
       :data:`scgo.constants.DEFAULT_UMA_TASK`
       (RPBE+D3 is already in those labels; do not add another correction).
       The UPET preset is :data:`scgo.constants.DEFAULT_UPET_MODEL` at
       :data:`scgo.constants.DEFAULT_UPET_VERSION`.
       Unsupported ``device`` values raise ``SCGOValidationError``.
   * - ``seed``
     - ``None``
     - Random seed (function argument overrides)
   * - ``fitness_strategy``
     - ``"low_energy"``
     - ``"low_energy"``, ``"high_energy"``, or ``"diversity"``
   * - ``diversity_reference_db``
     - ``None``
     - Glob pattern for reference DBs (for diversity mode)
   * - ``diversity_max_references``
     - ``100``
     - Cap on reference structures loaded for diversity scoring
   * - ``diversity_update_interval``
     - ``5``
     - Refresh diversity references every N BH iterations / GA generations.
       BH/GA slot copies default to ``None`` (inherit these top-level values).
   * - ``connectivity_factor``
     - ``None``
     - Bond cutoff: distance at most this factor times the Cordero sum (or the
       element/pair form). When ``None``, falls back to
       ``ClusterAdsorbateConfig``, then ``SurfaceSystemConfig``, then ``1.2``.
       Clashes use the 0.7 steric floor. See :doc:`/validation_and_constraints`.
   * - ``allow_cluster_fragmentation``
     - ``False``
     - Allow cluster to split (surface only)
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - Allow adsorbates without cluster contact
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Keep adsorbate fragments connected
   * - ``freeze_adsorbate_internal_geometry``
     - ``False``
     - Keep adsorbate fragments rigid
   * - ``freeze_core_geometry``
     - ``False``
     - Advanced rigid-core mode (``gas_cluster_adsorbate`` and
       ``surface_cluster_adsorbate`` only). Attaches ``FixAtoms`` to the
       nanoparticle core ``[n_slab : n_slab + n_core]`` and restricts GA/BH
       moves and crossover to adsorbate fragments.
   * - ``reference_core``
     - ``None``
     - Optional ASE ``Atoms`` template for the frozen nanoparticle core (either
       ``n_core`` core atoms or ``n_slab + n_core`` slab+core atoms; requires
       ``freeze_core_geometry=True``). When omitted under
       ``freeze_core_geometry=True``, GO relaxes one canonical bare core seed
       and reuses its exact coordinates across all candidates.
   * - ``go_target_mode``
     - ``"any"``
     - ``"any"`` (default, balanced core + adsorbate sampling), or advanced
       opt-in targeting ``"adsorbate_repositioning"`` (multi-site seeding per
       core, adsorbate-focused mutations/crossover) or
       ``"nanoparticle_restructuring"`` (boosted core-shape operators) on
       ``*_cluster_adsorbate`` types. Operator-level targeting is supported by
       GA; BH accepts ``"any"`` (or ``"adsorbate_repositioning"`` together with
       ``freeze_core_geometry=True``) and raises ``SCGOValidationError``
       otherwise.
   * - ``target_point_group``
     - ``None``
     - Optional Schoenflies label for the nanoparticle core (e.g. ``C2v``).
       Init uses libmolsymm Wyckoff / ``SubgroupAssembly``. Validation accepts
       the target or a higher containing group. Exact asymmetric-unit
       enforcement is bare ``gas_cluster`` only. Soft cluster modes may break
       the group (``point_group_broken``). Bare ``surface`` /
       ``surface_adsorbate`` ignore these keys. See
       :doc:`/api/system_types_guide` and :doc:`/api/symmetry`.
   * - ``symmetry_tol``
     - ``1e-3``
     - Geometry tolerance (Å) for libmolsymm analysis.
   * - ``symmetry_rmsd_max``
     - ``0.05``
     - Max RMS (Å) when re-symmetrizing a drifted bare-gas core that still
       contains the target group.
   * - ``surface_config``
     - ``None``
     - Required for surface runs. Prefer the run-function ``surface_config=``;
       a top-level key in ``go_params`` is enough when that argument is omitted.
   * - ``cluster_adsorbate_config``
     - ``None``
     - Adsorbate placement and fallback connectivity knobs
       (:class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`);
       accepted in both ``go_params`` and ``ts_params``.
   * - ``n_jobs``
     - ``1``
     - Single CPU parallelism knob. ``1`` = sequential; ``-1`` = all available
       CPUs; ``-2`` = all but one available CPU (both ``-1`` and ``-2`` respect
       process CPU affinity, cgroup, and SLURM allocation limits); or a positive
       worker count.
       Inherited by GA population init, GA offspring, and post-GO validation
       unless those stages are set explicitly.
   * - ``validation_n_jobs``
     - (optional)
     - Parallel workers for post-GO Hessian/force validation. ``None`` (default)
       inherits the top-level ``n_jobs``; an explicit value overrides it.
   * - ``validate_with_hessian``
     - ``False``
     - Run vibrational analysis
   * - ``tag_final_minima``
     - ``True``
     - Mark final structures in database
   * - ``fmax_threshold``
     - ``0.05``
     - Force threshold for validation (eV/\ :math:`\AA`)
   * - ``check_hessian``
     - ``True``
     - Check Hessian during validation
   * - ``imag_freq_threshold``
     - ``"auto"``
     - Imaginary frequency cutoff (cm\ :sup:`-1`); ``"auto"`` scales ``50.0`` by ``min(1, sqrt(20 / mu))`` against harmonic-mean mobile atomic mass ``mu`` (amu)
   * - ``adsorbate_definition``
     - ``None``
     - Normalized core/adsorbate partition (:class:`~scgo.system_types.AdsorbateDefinition`); populated automatically from ``adsorbates`` by high-level runners
   * - ``adsorbate_fragment_template``
     - ``None``
     - Reference adsorbate fragment ``Atoms`` template(s) used for initialization and mutation operators
   * - ``optimizer_params``
     - ``{"simple": ..., "bh": ..., "ga": ...}``
     - Per-algorithm hyperparameter slots (see subsections below)

The subsections below list **algorithm hyperparameters** only
(``optimizer_params["simple"|"bh"|"ga"]``). Do not put ``system_type``,
``surface_config``, or adsorbate identity keys in these slots. See
*Parameter resolution* above.

Uniqueness knobs are documented in :doc:`/uniqueness`.

**Simple** (``optimizer_params["simple"]``), used for 1-2 atom gas clusters only:

.. list-table::
   :widths: 25 10 65

   * - ``optimizer``
     - ``"FIRE"``
     - Local optimizer name
   * - ``fmax``
     - ``0.05``
     - Force convergence (eV/\ :math:`\AA`)
   * - ``niter``
     - ``1``
     - Reserved slot key (unused/stripped by ``simple_go``; relaxation step cap is ``niter_local_relaxation``)
   * - ``niter_local_relaxation``
     - ``"auto"``
     - Local relaxation budget
   * - ``energy_tolerance``
     - ``"auto"``
     - Energy window for campaign uniqueness (coupled to ``fmax`` and ``N_mobile`` within ``[0.015, 0.12]`` eV; see :doc:`/uniqueness`)
   * - ``comparator_tol``
     - ``0.05``
     - Overall shape mismatch still counted as the same isomer
   * - ``comparator_pair_cor_max``
     - ``"auto"``
     - Largest allowed difference in any one interatomic distance (``~0.257 * d_cov``)
   * - ``comparator_n_top``
     - ``None``
     - Leave ``None``; uses the moving atoms for this system type
       (see :doc:`/uniqueness`)

**GA** (``optimizer_params["ga"]``):

Parallelism is driven by the top-level ``params["n_jobs"]`` knob (default ``1``,
sequential). Set ``-2`` or ``-1`` to parallelize population initialization,
offspring construction, and post-GO validation together. Per-stage keys
(``n_jobs_population_init``, ``n_jobs_offspring``, ``validation_n_jobs``)
override that default when set. See :doc:`/installation` for full semantics.
:func:`~scgo.param_presets.get_torchsim_ga_params` (MACE/UMA/UPET,
``effort="auto"`` and ``effort="benchmark"``) defaults to ``-2``
(:func:`~scgo.param_presets.get_low_effort_torchsim_ga_params` defaults to ``1``).

.. code-block:: python

   params = get_default_params()
   params["n_jobs"] = -2  # one switch parallelizes population init, offspring, and validation

.. list-table::
   :widths: 25 10 65

   * - ``optimizer``
     - ``"FIRE"``
     - Local optimizer name (or ASE ``Optimizer`` class) when using ASE local
       relaxation
   * - ``population_size``
     - ``"auto"``
     - Number of structures in each generation. ``"auto"`` widens this when
       the arrangement count asks for more slots than the atom-count square,
       and never goes below the count set by how many atoms are moving.
       See :doc:`/search_effort`.
   * - ``niter``
     - ``"auto"``
     - Number of generations. ``"auto"`` follows how many atoms are moving,
       until the population would pass 1000. See :doc:`/search_effort`.
   * - ``niter_local_relaxation``
     - ``"auto"``
     - Local relaxation step budget per candidate. ``"auto"`` scales with the
       moving-atom count and is floored at ``400`` on surface GA runs (explicit
       integers below ``400`` are honored with a warning). See :doc:`/search_effort`.
   * - ``mutation_probability``
     - ``0.4``
     - Probability of mutating each structure
   * - ``offspring_fraction``
     - ``0.5``
     - Fraction of population replaced each generation
   * - ``fmax``
     - ``0.05``
     - Force convergence (eV/\ :math:`\AA`)
   * - ``vacuum``
     - ``10.0``
     - Vacuum around clusters (\ :math:`\AA`)
   * - ``previous_search_glob``
     - (optional, ``"**/*.db"``)
     - Optional override for the glob pattern used to discover prior ``*.db``
       searches during GA population initialization
   * - ``energy_tolerance``
     - ``"auto"``
     - Energy window for in-search and campaign uniqueness (coupled to ``fmax`` and ``N_mobile`` within ``[0.015, 0.12]`` eV; see :doc:`/uniqueness`)
   * - ``comparator_tol``
     - ``0.05``
     - Overall shape mismatch still counted as the same isomer
   * - ``comparator_pair_cor_max``
     - ``"auto"``
     - Largest allowed difference in any one interatomic distance (``~0.257 * d_cov``, or ``~0.165 * d_cov`` for supported clusters)
   * - ``comparator_n_top``
     - ``None``
     - Leave ``None``; uses the moving atoms for this system type
       (see :doc:`/uniqueness`)
   * - ``comparator_component_weights``
     - ``None``
     - Per-role block weights, e.g. ``{"mobile_slab": 0.2}`` (see :doc:`/uniqueness`)
   * - ``comparator_cross_weight``
     - ``1.0``
     - Weight of cross-block binding-geometry distance terms
   * - ``use_adaptive_mutations``
     - ``True``
     - Auto-adjust mutation operator weights and strengths across generations
       (``False`` keeps the same operator pool with constant initial weights)
   * - ``early_stopping_niter``
     - ``10``
     - Stop if no improvement for N generations
   * - ``n_jobs_population_init``
     - ``None`` (inherits ``n_jobs``)
     - Workers for population initialization. ``None`` inherits the top-level
       ``params["n_jobs"]``; pass ``-1``, ``-2``, or a positive worker count to
       override.
   * - ``n_jobs_offspring``
     - ``None`` (inherits ``n_jobs``)
     - Workers for offspring construction. Same semantics as
       ``n_jobs_population_init``.
   * - ``write_timing_json``
     - ``False``
     - Write ``{run_dir}/timing.json``; enables GO+TS rollup timing JSON in ``run_go_ts*``
   * - ``detailed_timing``
     - ``False``
     - Include per-generation timing
   * - ``stagnation_trigger``
     - ``4``
     - Generations without improvement before adaptive mutation boost
   * - ``stagnation_full_trigger``
     - ``8``
     - Stronger stagnation threshold
   * - ``aggressive_burst_multiplier``
     - ``1.8``
     - Mutation-rate multiplier on stagnation
   * - ``max_mutation_probability``
     - ``0.65``
     - Cap on adaptive mutation probability
   * - ``batch_size``
     - ``None``
     - TorchSim batch size. One GPU relax worker runs the whole GA; offspring
       construction overlaps that worker. A set ``batch_size`` uses
       double-buffered waves; ``None`` feeds the full in-flight set.
   * - ``relaxer``
     - ``None``
     - Optional pre-built ``TorchSimBatchRelaxer`` instance (must match ``calculator`` / ``model_name``). Declarative MLIP GA presets leave this ``None`` so ``ga_go`` lazily builds a single weight-sharing relaxer from the loaded calculator.
   * - ``torchsim_params``
     - ``None``
     - Optional dict forwarded to ``build_torchsim_relaxer`` when ``ga_go`` lazily constructs a weight-sharing ``TorchSimBatchRelaxer`` (set to ``{"autobatcher": True}`` by declarative MLIP GA presets)
   * - ``ga_adaptive_retry_enabled``
     - ``True``
     - Adapt per-generation offspring retry cap between floor and ceiling multipliers based on wave acceptance rate
   * - ``ga_retry_floor_multiplier``
     - ``4``
     - Minimum per-generation retry budget multiplier (``>= 1``) when ``ga_adaptive_retry_enabled=True``
   * - ``ga_retry_ceiling_multiplier``
     - ``15``
     - Maximum per-generation retry budget multiplier (``>= ga_retry_floor_multiplier``) when ``ga_adaptive_retry_enabled=True``

Per-slot overrides are also allowlisted in ``optimizer_params["ga"]`` (and
``optimizer_params["bh"]``) for ``fitness_strategy``,
``diversity_reference_db``, ``diversity_max_references``,
``diversity_update_interval`` (preset slot defaults are ``None``, inheriting
top-level ``go_params``), ``enforce_adsorbate_subgraph_integrity``,
``freeze_adsorbate_internal_geometry``, ``freeze_core_geometry``, and
``go_target_mode``.

**BH** (``optimizer_params["bh"]``):

.. list-table::
   :widths: 25 10 65

   * - ``optimizer``
     - ``"FIRE"``
     - Local optimizer name in :func:`~scgo.param_presets.get_default_params`
       (raw ``bh_go`` defaults to ``"LBFGS"``)
   * - ``fmax``
     - ``0.05``
     - Force convergence (eV/\ :math:`\AA`)
   * - ``niter``
     - ``"auto"``
     - Number of basin-hopping moves. ``"auto"`` grows from a unary three-atom
       hop count with the same arrangement factor as a genetic algorithm, stays
       between the moving-atom hop count and 1000, and for a slab or an empty
       core scales that hop count by the site term instead of the slot square.
       See :doc:`/search_effort`.
   * - ``niter_local_relaxation``
     - ``"auto"``
     - Local relaxation step budget per trial move (scales with moving-atom
       count; see :doc:`/search_effort`)
   * - ``temperature``
     - ``"auto"``
     - Metropolis energy scale for accepting uphill moves (eV; ``"auto"`` tracks an EMA of relaxed ``|ΔE|`` clipped to ``[0.02, 5.0]`` eV; explicit float overrides)
   * - ``dr``
     - ``"auto"``
     - Maximum step size (\ :math:`\AA`; ``"auto"`` starts at ``0.25 * d_cov`` and adapts via Robbins-Monro toward ~45% acceptance; explicit float overrides)
   * - ``move_fraction``
     - ``0.3``
     - Fraction of atoms to move
   * - ``deduplicate``
     - ``True``
     - BH end-of-run uniqueness pass (campaign filtering still runs)
   * - ``energy_tolerance``
     - ``"auto"``
     - Energy window for uniqueness (see :doc:`/uniqueness`)
   * - ``move_strategy``
     - ``"random"``
     - Atom move strategy
   * - ``comparator_tol``
     - ``0.05``
     - Overall shape mismatch still counted as the same isomer
   * - ``comparator_pair_cor_max``
     - ``"auto"``
     - Largest allowed difference in any one interatomic distance (``~0.257 * d_cov``, or ``~0.165 * d_cov`` for supported clusters)
   * - ``comparator_n_top``
     - ``None``
     - Leave ``None``; uses the moving atoms for this system type
       (see :doc:`/uniqueness`)
   * - ``comparator_component_weights``
     - ``None``
     - Per-role block weights, e.g. ``{"mobile_slab": 0.2}`` (see :doc:`/uniqueness`)
   * - ``comparator_cross_weight``
     - ``1.0``
     - Weight of cross-block binding-geometry distance terms
   * - ``write_timing_json``
     - ``False``
     - Write ``{run_dir}/timing.json``; enables ``go_ts_timing.json`` rollup in ``run_go_ts``
   * - ``detailed_timing``
     - ``False``
     - Include per-iteration timing breakdown
   * - ``n_slab``
     - ``0``
     - Number of leading slab atoms (inferred automatically from ``surface_config`` by high-level runners)

TS Parameters
-------------

Passed as ``ts_params`` to ``run_ts_search``, ``run_ts_campaign``, ``run_go_ts``, etc. Sparse dicts are merged with :func:`~scgo.param_presets.get_ts_search_params` defaults at run time.

**Pair selection** below describes how pairs are chosen. Most runs only change
``max_pairs`` and the calculator. Pairing and NEB defaults depend on the
system type and rarely need edits.

**Core:**

.. list-table::
   :widths: 25 10 60

   * - ``calculator``
     - ``"MACE"``
     - Calculator for TS search
   * - ``calculator_kwargs``
     - ``default_calculator_kwargs(calculator)``
     - Calculator options, resolved via
       :func:`~scgo.param_presets.default_calculator_kwargs` (for ``"MACE"``,
       ``{"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}``; in
       ``run_go_ts*``, inherited from merged ``go_params`` unless ``ts_params``
       changes ``calculator``)
   * - ``surface_config``
     - ``None`` (required on surface types)
     - :class:`~scgo.surface.config.SurfaceSystemConfig` for surface system
       types; must agree with the run ``surface_config=`` argument when both are
       set
   * - ``seed``
     - ``None``
     - Optional random seed; must agree with ``seed=`` and
       ``go_params["seed"]`` when more than one is set
   * - ``max_pairs``
     - ``None``
     - Maximum endpoint pairs that run NEB (``None`` = all survivors). Soft
       ``pair_score_*`` ranking only matters when this caps the pool. Adsorbate
       searches may select more candidates first (see **Budget and oversampling**
       below); the runner always truncates to this value before
       NEB.
   * - ``energy_gap_threshold``
     - ``2.0`` / ``4.0`` (bare ``surface``) / ``0.75`` (adsorbate)
     - Hard max energy gap between endpoints (eV); pairs above this are skipped
   * - ``use_torchsim``
     - ``True`` (MACE, UMA, UPET) / ``False`` (other calculators)
     - Use TorchSim for NEB (automatically disabled for non-TorchSim calculators such as EMT)
   * - ``torchsim_params``
     - ``None``
     - Optional dict of extra overrides merged onto the runner-constructed
       TorchSim relaxer parameters
   * - ``dedupe_minima``
     - ``True``
     - Drop duplicate GO minima before pairing (GO uniqueness; see
       :doc:`/uniqueness`). For slab-search types the mobile tail is
       compared, so distinct top-layer registries are kept. The frozen
       bottom slab does not dilute the comparison. Other types compare the
       trailing mobile core plus adsorbate atoms.
   * - ``tag_ts_in_db``
     - ``True``
     - Tag unique successful saddles in the minima databases (consumed by TS
       resume and downstream loading). Settable via ``ts_params``.
   * - ``connectivity_factor``
     - ``None``
     - Same bond-cutoff spec as GO (float or per-element/pair dict); when ``None``,
       resolved with the same fallback precedence
       (``ClusterAdsorbateConfig`` → ``SurfaceSystemConfig`` → ``1.2``) for TS
       structural gates.
   * - ``cluster_adsorbate_config``
     - ``None``
     - Optional :class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`;
       supplies fallback ``structure_connectivity_factor`` for TS validation
       when ``connectivity_factor`` is omitted.
   * - ``allow_cluster_fragmentation``
     - ``True`` (``surface_cluster``, ``surface``, ``surface_adsorbate``) / ``False`` (otherwise)
     - Allow multiple disconnected mobile core/slab subgroups along NEB paths on
       surfaces (kept ``False`` by default for ``surface_cluster_adsorbate`` and
       gas types).
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - Allow adsorbate-only mobile subgroups on the slab without cluster contact.
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Require each adsorbate fragment to remain internally connected.
   * - ``similarity_tolerance``
     - ``0.05``
     - Overall shape mismatch for TS uniqueness (same role as GO
       ``comparator_tol``; see :doc:`/uniqueness`)
   * - ``similarity_pair_cor_max``
     - ``"auto"``
     - Largest allowed distance difference for TS uniqueness (``~0.0368 * d_cov``,
       ``0.1`` Å at Pt reference scale; see :doc:`/uniqueness`)
   * - ``ts_target_mode``
     - ``"any"``
     - Default ``"any"`` targets any transition mechanism sorted by
       success-chance heuristics. Advanced opt-in modes on
       ``gas_cluster_adsorbate`` and ``surface_cluster_adsorbate`` target
       ``"adsorbate_repositioning"`` (same-core site hops) or
       ``"nanoparticle_restructuring"`` (core isomer/registry changes) in both
       pair selection and post-NEB saddle-mode gating.
   * - ``freeze_core_geometry``
     - ``False``
     - Advanced rigid-core NEB mode on ``*_cluster_adsorbate`` types. Freezes
       nanoparticle core ``[n_slab : n_slab + n_core]`` via ``FixAtoms`` across
       all band images (polishing flexible-pool product adsorbates onto the
       reactant core when needed); incompatible with
       ``ts_target_mode="nanoparticle_restructuring"``.
   * - ``pair_core_rms_min`` / ``pair_ads_hop_min`` / ``pair_ads_hop_max``
     - ``None`` (mode-dependent when targeted)
     - Optional explicit overrides (Å) for minimum core RMS and adsorbate site
       hop bounds during ``*_cluster_adsorbate`` pair selection and mechanism
       gating.
   * - ``pair_core_rms_max``
     - ``"auto"`` (``None`` on bare types)
     - Hard max core RMS (Å) for adsorbate plus core pairing (``0.72 * d_cov`` in gas, ``0.88 * d_cov`` on surfaces when ``ts_target_mode="any"``). Gas cores are
       fingerprint-matched and Kabsch-aligned (with reflection-seeded symmetry tie-breaking),
       then spatially rematched. Slab cores stay in the lab frame. Pair
       selection and NEB endpoint prep share this overlay.
   * - ``pair_score_*``
     - ``"auto"`` scales + normalized weights
     - Soft ranking scales (derived from surviving-pool quantiles anchored by ``d_cov``) and weights (gap / distinct / mismatch / core)
   * - ``minima_energy_tolerance``
     - ``"auto"``
     - Energy window when dropping duplicate GO minima before pairing
       (see :doc:`/uniqueness`)
   * - ``dedupe_ts``
     - ``True``
     - Keep unique successful saddles in ``final_unique_ts/``
   * - ``ts_energy_tolerance``
     - ``"auto"``
     - Energy window for that TS uniqueness pass (geometry uses
       ``similarity_*``)
   * - ``require_first_order_saddle``
     - ``True``
     - Reject saddles whose vibrational analysis finds ``n_imaginary_modes != 1``
       or fails when an evaluator is available; set ``False`` to accept
       unverified or higher-order saddles
   * - ``hessian_max_mobile``
     - ``12``
     - Maximum number of mobile atoms for finite-difference Hessian verification
       (``None`` removes the cap; analytical MLIP Hessians ignore this cap)
   * - ``write_timing_json``
     - ``False``
     - Write ``{ts_run_dir}/timing.json``; enables ``go_ts_timing.json`` (or ``{path_key}_go_ts_timing.json`` in campaigns)

Unknown ``ts_params`` keys fail fast. They raise
:class:`~scgo.exceptions.SCGOValidationError` and list the bad keys and the
expected set. This mirrors GO. A typo like ``neb_fmx`` is caught immediately
and not ignored silently.

Direct calls to :func:`~scgo.ts_search.run_transition_state_search` that omit
NEB knobs use the same per-system presets
(:func:`~scgo.param_presets.get_ts_defaults`) as ``get_ts_search_params``.
Across all six system types, ``neb_n_images``, ``neb_spring_constant``,
``neb_steps``, ``torchsim_max_steps``, and ``parallel_neb_max_batch_atoms``
default to ``"auto"``: band image count, spring stiffness, and step budget are
resolved from the **mobile-only** composition, aligned path arc length, and
mean covalent bond diameter ``d_cov`` via
:func:`~scgo.ts_search.neb_interpolation.resolve_neb_band_params` (frozen slab
atoms never inflate ``neb_steps``). MIC and cell remap follow the system
policy.

**Pair selection**
(:func:`~scgo.ts_search.transition_state_io.select_structure_pairs`;
defaults from
:func:`~scgo.pair_selection_defaults.pair_selection_param_defaults`;
select budget from
:func:`~scgo.ts_search.transition_state_io.resolve_ts_pair_select_cap`):

Before any NEB force evaluation, SCGO:

1. Loads (and optionally deduplicates) GO minima.
2. Enumerates candidate endpoint pairs.
3. Applies **hard gates** (energy gap, similarity / mismatch / core RMS).
4. Soft-ranks survivors with ``pair_score_*``.
5. Truncates to the select cap from ``resolve_ts_pair_select_cap``.
6. Whenever ``max_endpoint_mismatch`` is set (all surface and adsorbate
   presets, or bare gas with an explicit threshold): screens the candidate pool
   by IDPP path quality on TorchSim (robust interior first; within that tier,
   ascending prominence) or CPU geometry otherwise, and keeps the top
   ``max_pairs`` survivors (or all screened survivors when ``max_pairs=None``).
7. Truncates to ``max_pairs`` again, then runs NEB.

Minima are laid out ``[slab | core | adsorbate]``. Hard gates differ by
regime:

- **Bare** (``gas_cluster`` / ``surface_cluster`` / ``surface``): fingerprint
  the full mobile region. Skip similar pairs. Optionally gate on
  ``max_endpoint_mismatch``.
- **Adsorbate plus metal core**: fingerprint the core only. Do not skip
  similar cores. Site hops look identical. Gate core difference with
  ``max_endpoint_mismatch`` and ``pair_core_rms_max``. Soft rank favors mid
  energy gap, similar cores, and some adsorbate motion.
- **Adsorbate-only slab** (no mobile core): do not skip similar. Gate on
  adsorbate travel via ``max_endpoint_mismatch``.

Hard gates always apply. Soft ``pair_score_*`` terms only order candidates
when a finite cap truncates the list.

**Budget and oversampling**

``max_pairs`` is the number of NEBs you pay for.

- **Bare ``gas_cluster``** leaves ``max_endpoint_mismatch=None`` by default and
  uses ``max_pairs`` directly as the select cap (setting
  ``max_endpoint_mismatch`` explicitly turns oversampling on there too).
- **All presets with ``max_endpoint_mismatch`` set** (all five surface and
  adsorbate system types) screen candidates by two-tier interior IDPP profile
  (clear barriers ``>= 0.35`` eV ordered by ascending prominence first, then
  shallow barriers ``0.05..0.35`` eV ordered by descending prominence, falling
  back to CPU geometry backfill when reference energies are unavailable). This
  screening runs both when ``max_pairs=None`` and when ``max_pairs=N`` is
  positive; for positive ``max_pairs=N``, the select pool oversamples
  monotonically to ``min(10 * max_pairs, max(2 * max_pairs, 50))``
  (:func:`~scgo.ts_search.transition_state_io.resolve_ts_pair_select_cap`) before
  truncating to ``max_pairs`` for NEB.

Per-system-type defaults (with a caller-set ``max_pairs=N``):

.. list-table::
   :widths: 28 18 18 36
   :header-rows: 1

   * - System type
     - Default ``max_endpoint_mismatch``
     - Oversample select?
     - Select cap → NEB count
   * - ``gas_cluster``
     - ``None``
     - No (unless set)
     - ``N`` → ``N``
   * - ``surface_cluster``
     - ``"auto"`` (``1.00 * d_cov``)
     - Yes
     - up to ``min(10 * N, max(2 * N, 50))`` → ``N``
   * - ``surface``
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)
     - Yes
     - up to ``min(10 * N, max(2 * N, 50))`` → ``N``
   * - ``gas_cluster_adsorbate``
     - ``"auto"`` (``0.75 * d_cov``)
     - Yes
     - up to ``min(10 * N, max(2 * N, 50))`` → ``N``
   * - ``surface_cluster_adsorbate``
     - ``"auto"`` (``1.00 * d_cov``)
     - Yes
     - up to ``min(10 * N, max(2 * N, 50))`` → ``N``
   * - ``surface_adsorbate``
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)
     - Yes
     - up to ``min(10 * N, max(2 * N, 50))`` → ``N``

Per-system-type values for these knobs are returned by
:func:`~scgo.pair_selection_defaults.pair_selection_param_defaults`
(see its API entry in :doc:`/api/validation_and_constraints_api`).
Meaning of each soft term:

- ``pair_score_gap_*``: prefer energy gaps near ``gap_center`` (not too near
  degenerate, not near the hard ``energy_gap_threshold``).
- ``pair_score_cum_scale`` + ``w_distinct``: bare systems reward fingerprint
  distinctness; adsorbate systems reward max adsorbate atom displacement after
  core alignment (site hop).
- ``pair_score_mismatch_scale`` + ``w_mismatch``: bare systems tolerate some
  fingerprint difference; adsorbate systems prefer small core difference.
- ``pair_score_core_rms_scale`` + ``w_core``: adsorbate+core only; prefer small
  core RMS after matching. Gas cores use fingerprint correspondence then
  Kabsch (slab cores stay in the lab frame). The same overlay is applied
  before adsorbate hop scoring and before NEB interpolation.

Override any of these in ``ts_params``. If the adsorbate pair pool is empty,
logs include skip counts (energy gap, mismatch, core RMS, and so on).

**NEB:**

.. list-table::
   :widths: 25 15 50

   * - ``neb_n_images``
     - ``"auto"``
     - Number of interior images (derived from aligned path arc length and ``d_cov``, floored at ``5`` bare / ``7`` adsorbate and capped at ``11``)
   * - ``neb_steps``
     - ``"auto"``
     - Maximum optimization steps (derived from mobile atom count, image count, and ``neb_fmax``)
   * - ``neb_fmax``
     - ``0.05``
     - Force convergence (eV/\ :math:`\AA`); shared across all system types
   * - ``neb_spring_constant``
     - ``"auto"``
     - Spring constant (eV/\ :math:`\AA`\ :sup:`2`, scaled as ``~1 / d_cov^2``)
   * - ``neb_climb``
     - ``True``
     - Use climbing image (coarse Stage-1 valley pre-relax at ``max(fmax, 0.30)`` before climb when appropriate)
   * - ``use_parallel_neb``
     - ``True`` (MACE, UMA, UPET) / ``False`` (other calculators)
     - Optimize multiple NEB bands concurrently via TorchSim optimizer groups (``group_idx``) and ``InFlightAutoBatcher`` (all system types)
   * - ``parallel_neb_max_bands``
     - ``None``
     - Optional cap on concurrent in-flight bands in a TorchSim NEB batch.
       Defaults to ``None`` across all system types so data-center and
       workstation GPUs fuse as many bands as fit in VRAM (~70% target).
       Applies **simultaneously** with ``parallel_neb_max_batch_atoms`` when set.
   * - ``parallel_neb_max_batch_atoms``
     - ``"auto"``
     - Atom budget (sum of ``n_images * n_atoms``) for fused parallel NEB.
       ``"auto"`` and ``None`` delegate directly to ``TorchSimBatchRelaxer``'s
       live-model VRAM calibrator (``target_vram_fraction=0.70`` of free CUDA
       VRAM with automatic ``0.85x`` verification and ``0.78x`` runtime scaler
       backoff); pass a positive integer to enforce a hard atom ceiling on
       shared multi-tenant GPUs.
   * - ``max_endpoint_mismatch``
     - ``None`` (bare gas) / ``"auto"`` (all surface and adsorbate presets)
     - Geometric gate (Å) on comparator difference (``"auto"`` resolves in units
       of ``d_cov``). When set, it also enables the pre-NEB
       endpoint-displacement check. For adsorbate plus metal core, it gates
       core difference. Identical-core site hops are kept. For adsorbate-only
       slabs, it gates adsorbate travel.
   * - ``neb_prescreen_clash_distance``
     - ``0.4``
     - Covalent clash scale for interior images, the same for every system type.
       Any mobile–mobile or mobile–slab pair closer than this times the covalent
       sum is rejected.
   * - ``min_saddle_prominence``
     - ``0.05``
     - Minimum interior-max prominence (eV) above both endpoints for a band to pass the pre-NEB energy profile gate.
   * - ``neb_max_spurious_barrier``
     - ``8.0`` / ``12.0`` (``surface_cluster`` and ``surface``)
     - Maximum allowed IDPP / final barrier (eV) before a band is rejected as
       discontinuous. ``surface_cluster`` and ``surface`` use ``12.0`` so
       metal-deposit and covalent vacancy-hop IDPP barriers can still reach a
       converged CI-NEB band.
   * - ``neb_align_endpoints``
     - ``True``
     - Align endpoints before interpolation
   * - ``neb_interpolation_mic``
     - ``False`` (gas) / ``True`` (surface)
     - Use minimum image convention
   * - ``neb_surface_cell_remap``
     - ``False`` (gas) / ``True`` (surface)
     - Remap product mobile fragments across in-plane periodic lattice images
       before NEB interpolation
   * - ``neb_surface_max_lattice_shift``
     - ``1``
     - Maximum integer in-plane lattice shift searched per periodic axis during
       ``neb_surface_cell_remap``
   * - ``neb_perturb_sigma``
     - ``0.0``
     - Gaussian perturbation on band (Å)
   * - ``neb_interpolation_method``
     - ``"idpp"``
     - Interpolation method
   * - ``neb_tangent_method``
     - ``"improvedtangent"``
     - NEB tangent method (``improvedtangent`` used natively by TorchSim NEB and preferred on ASE over ``aseneb``)
   * - ``neb_interpolation_bond_tolerance_a``
     - ``0.5``
     - Post-interpolation FixBondLengths stretch diagnostic (Å); warns, never
       raises. Applied on the serial, parallel, and IDPP-screen paths. Rigid
       fragment agreement uses the tighter ``NEB_RIGID_FRAGMENT_TOLERANCE_A``
       (0.05 Å).
   * - ``layer_cluster_threshold_ang``
     - ``"auto"``
     - Layer-clustering threshold (``"auto"`` adaptive bimodal rumple-vs-interlayer
       gap detection, or explicit Å float) used when resolving which slab layers
       count as distinct for NEB endpoint ``FixAtoms`` attachment
       (``n_relax_top_slab_layers`` / ``n_fix_bottom_slab_layers`` modes).
   * - ``binding_penetration_tolerance_a``
     - ``0.1``
     - Mobile-atoms-below-slab-top tolerance (Å) for the post-NEB surface
       geometry gate.
   * - ``torchsim_fmax``
     - ``0.05``
     - TorchSim force tolerance (mapped internally). Keep equal to ``neb_fmax`` unless you intentionally diverge them
   * - ``torchsim_max_steps``
     - ``"auto"``
     - TorchSim step budget (mapped internally from ``neb_steps``)

**NEB pre-screen gates:** path and energy-profile checks, plus per-type
defaults, live in :doc:`/validation_and_constraints`. Bare ``gas_cluster``
leaves ``max_endpoint_mismatch`` as ``None`` (disabling only the upper
displacement cap) while still running the energy-profile screen whenever
``min_saddle_prominence`` or ``neb_max_spurious_barrier`` is set.

**Adsorbate NEB specifics** (beyond those gates):

- Fragment-wise adsorbate matching and core-anchored alignment
- Pair selection / oversampling: see **Budget and oversampling** under
  **Pair selection** above (screening is active whenever
  ``max_endpoint_mismatch`` is set, including ``max_pairs=None``; oversampling
  applies when ``max_pairs`` is positive)
- Climbing NEB: coarse Stage-1 valley pre-relax (``fmax=max(neb_fmax, 0.30)``) runs before
  climb on bare systems and on adsorbate paths with IDPP interior barrier
  ``≥ 0.30`` eV; shallower adsorbate hops climb directly from step 0
- Finalize also rejects barriers above ``neb_max_spurious_barrier``
  (adsorbate presets keep ``8.0`` eV)

**Surface NEB (differences from gas):**

- ``neb_interpolation_mic=True`` (forced)
- ``neb_surface_cell_remap=True``
- ``neb_surface_max_lattice_shift=1``
- ``parallel_neb_max_bands=None`` and ``parallel_neb_max_batch_atoms="auto"``
  (sized dynamically to ~70% of free GPU VRAM via live-model calibration;
  explicit integer caps apply simultaneously when set)

Surface path prep (always on for slab / 2D-PBC bands):

- Intact mobile moieties, lone adatoms, and unfixed top-layer slab atoms are
  unwrapped continuously into the reactant :math:`\mathbb{R}^3` frame
  (:func:`~scgo.ts_search.neb_surface.consistent_product_positions`) before
  continuous linear seeding and constrained periodic IDPP (``mic=True``).
- Discrete in-plane 2D Bravais :math:`SL_2(\mathbb{Z})` symmetries (proper
  rotations plus nonsymmorphic sublattice shifts, validated on slab atoms)
  compete with one shared lattice image per bonded fragment (lone adatoms wrap
  by minimum image). A symmetry copy whose product single-point drifts more
  than ``0.1`` eV from the stored minimum is skipped.
- Finalize writes vibrational characterization fields
  (``fidelity_single_step``, ``fidelity_energy_at_bond_change``,
  ``saddle_verified``, optional ``n_imaginary_modes``,
  ``ts_imaginary_freq_cm``, and ``ts_mode_tangent_overlap``, evaluated
  analytically via backpropagation Hessians on MACE + r²SCAN-D3, UMA, and UPET,
  or unconstrained ``0.002`` Å central finite differences on classical/custom
  potentials up to ``hessian_max_mobile`` mobile atoms, default ``12`` or
  ``None`` for unlimited). When ``require_first_order_saddle=True`` (default),
  finalize rejects candidates with ``n_imaginary_modes != 1`` as well as
  unverified candidates when an evaluator is available (e.g., when
  ``n_mobile > hessian_max_mobile`` without an analytical Hessian or when
  Hessian evaluation fails); pass ``require_first_order_saddle=False`` or raise
  ``hessian_max_mobile`` to override. On ``*_cluster_adsorbate`` systems,
  finalize also records
  ``ts_mechanism``, ``endpoint_core_rms``, ``endpoint_ads_hop``, ``ts_core_rms``,
  and mass-independent Cartesian mode weights (``ts_mode_core_weight``,
  ``ts_mode_adsorbate_weight``)—purely diagnostic under ``ts_target_mode="any"``
  and enforced as a mechanism gate when ``ts_target_mode != "any"``. See
  :doc:`/output_layout` and :mod:`scgo.ts_search.neb_surface`.

Surface Config
--------------

.. list-table::
   :widths: 25 10 65

   * - ``slab``
     - Required
     - ASE Atoms object
   * - ``name``
     - ``"slab"``
     - Path-key surface segment (filesystem-safe). Graphite preset uses
       ``"graphite"`` (e.g. ``Pt5_OH_OH_graphite_searches``).
   * - ``adsorption_height_min``
     - ``None``
     - ``None`` derives the gap from the steric floor of the lowest cluster
       atom against the top layer. An explicit value (\ :math:`\AA`) is
       intersected with that covalent window and cannot go below the floor.
   * - ``adsorption_height_max``
     - ``None``
     - ``None`` derives the ceiling from the bond cutoff of those same pairs.
       An explicit value is intersected with that window and cannot pass the
       cutoff.
   * - ``surface_normal_axis``
     - ``2``
     - Normal axis (0=x, 1=y, 2=z)
   * - ``fix_all_slab_atoms``
     - ``True``
     - Keep entire slab frozen
   * - ``n_relax_top_slab_layers``
     - ``None``
     - Top layers to relax
   * - ``n_fix_bottom_slab_layers``
     - ``None``
     - Bottom layers to freeze
   * - ``layer_cluster_threshold_ang``
     - ``"auto"``
     - Vertical gap threshold (\ :math:`\AA`) for grouping slab atoms into layers (``"auto"`` uses adaptive bimodal rumple-vs-interlayer gap detection)
   * - ``defect_bias_probability``
     - ``0.0`` (class & pristine/doped presets) / ``0.5`` (all vacancy presets)
     - Fraction (0.0 to 1.0) of placements biased onto a recorded slab vacancy.
       Defaults to ``0.5`` on all vacancy presets
       (``make_defected_graphite_surface_config`` and
       ``make_graphene_surface_config(..., monovacancy=True)``) and ``0.0``
       otherwise; ignored when the slab has no vacancy (see
       :doc:`/surface_slab_guide`).
   * - ``comparator_use_mic``
     - ``True``
     - Use MIC in structure comparator on surfaces
   * - ``cluster_init_vacuum``
     - ``8.0``
     - Extra vacuum for cluster init on slab
   * - ``init_mode``
     - ``"smart"``
     - Surface cluster init mode: ``smart``, ``seed+growth``, ``random_spherical``,
       or ``template`` (see :doc:`/api/initialization`)
   * - ``max_placement_attempts``
     - ``200`` (``SurfaceSystemConfig``); presets use ``1000``
     - Max cluster placement attempts on slab
   * - ``structure_connectivity_factor``
     - ``1.2``
     - Fallback bond-cutoff spec (float or dict; same forms as top-level
       ``connectivity_factor``, see :doc:`/validation_and_constraints`) when the
       GO/TS param is omitted. Used for slab-contact / supported-deposit checks,
       not only placement.

.. note::
   Use only one of the layer options, not both. See :doc:`/api/surface`.

.. note::
   :class:`~scgo.surface.config.SurfaceSystemConfig` and all graphite and graphene
   presets leave ``adsorption_height_min`` and ``adsorption_height_max`` as
   ``None`` so deposition samples the full species-derived covalent window from
   ``0.7 * (r_i + r_j)`` to ``connectivity_factor * (r_i + r_j)``. Any explicit
   band is intersected with that covalent window. See
   :doc:`/surface_slab_guide`.

.. note::
   Graphite and graphene presets default to the HOPG 5×5 × 3-layer footprint
   (~150 C atoms, ~12.3 Å hexagonal in-plane vectors, 30 Å total vacuum /
   ~36.7 Å cell height). Pass explicit ``slab_layers`` / ``slab_repeat_xy``
   (or ``nx`` / ``ny`` for graphene) to recover a smaller cell.

Adsorbate Config
----------------

.. list-table::
   :widths: 25 10 65

   * - ``height_min``
     - ``None``
     - ``None`` derives the floor from ``0.7 * (r_anchor + r_site)``. An
       explicit value (\ :math:`\AA`) is intersected with that covalent window.
   * - ``height_max``
     - ``None``
     - ``None`` derives the ceiling from the pair bond cutoff of the anchor
       and the nearest site atom. An explicit value is intersected with that
       window.
   * - ``max_placement_attempts``
     - ``80``
     - Maximum placement tries
   * - ``blmin_ratio``
     - ``0.7``
     - Steric floor. Placement does not go below ``0.7``.
   * - ``cell_margin``
     - ``6.0``
     - Per-side cubic cell clearance (\ :math:`\AA`) around combined gas-phase
       core + adsorbate structures (cell side = ``span + 2 * cell_margin``).
   * - ``random_spin_about_normal``
     - ``True``
     - Randomly spin multi-atom fragments around the outward site normal during
       placement.
   * - ``validate_combined_structure``
     - ``True``
     - Run combined steric and connectivity validation on placed core +
       adsorbate structures.
   * - ``structure_min_distance_factor``
     - ``0.7``
     - Same floor for the combined-structure check.
   * - ``structure_connectivity_factor``
     - ``1.2``
     - Fallback bond-cutoff spec (float or dict; same forms as top-level
       ``connectivity_factor``) when the GO/TS param is omitted.
   * - ``structure_check_clashes``
     - ``True``
     - Enforce steric clash checking during combined-structure validation.
   * - ``structure_check_connectivity``
     - ``True``
     - Enforce connectivity checking during combined-structure validation
       (suppressed for slab-only placement where supported-deposit rules apply).

See Also
----------

- :doc:`/quickstart` - How to use these parameters
- :doc:`/api/param_presets` - Preset functions and their defaults
- :doc:`/api/runner_api` - API function documentation
- :doc:`/validation_and_constraints` - How validation and constraints interact
