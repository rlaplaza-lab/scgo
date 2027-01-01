Configuration and GO parameters
===============================

Reference for parameter resolution, verbosity, and every key in
``params`` / ``go_params``. Transition-state and NEB settings live in
:doc:`/ts_and_neb`; surface slab options live in :doc:`/surface_slab_guide`;
adsorbate placement options live on
:class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`
(:doc:`/api/cluster_adsorbate`). Preset builders are in
:doc:`/api/param_presets`.

Parameter resolution
--------------------

High-level ``run_*`` functions accept ``None`` (full defaults), a sparse
override dict (deep-merged onto defaults), or a modified preset dict:

- ``params`` / ``go_params`` merge recursively onto
  :func:`~scgo.param_presets.get_default_params` via
  :func:`~scgo.utils.run_helpers.initialize_params`. Changing ``calculator``
  replaces ``calculator_kwargs`` wholesale from
  :func:`~scgo.param_presets.default_calculator_kwargs` before applying your
  keys, so MACE keys never leak into EMT, UMA, or UPET.
- ``ts_params`` merge onto :func:`~scgo.param_presets.get_ts_search_params`
  via :func:`~scgo.utils.run_helpers.initialize_ts_params`. In ``run_go_ts*``,
  TS inherits calculator settings from merged ``go_params`` unless
  ``ts_params`` sets ``calculator``.
- **Forbidden placements:** Pass ``system_type`` as a ``run_*`` argument, never
  at the top level of ``go_params`` / ``ts_params``. Never put identity keys
  (``system_type``, ``surface_config``, ``adsorbate_definition``,
  ``adsorbate_fragment_template``, ``cluster_adsorbate_config``,
  ``reference_core``) inside ``optimizer_params`` slots.
- **Run kwargs vs. dict keys:** Prefer passing ``surface_config``,
  ``adsorbates``, ``seed``, ``verbosity``, and ``output_*`` on the ``run_*``
  call. Top-level ``surface_config`` / adsorbate keys in ``go_params`` or
  ``ts_params`` are accepted when omitted on the call, and must agree if both
  are set. Unknown keys fail fast with
  :class:`~scgo.exceptions.SCGOValidationError`.

Verbosity levels (``verbosity=`` argument on ``run_*``):

.. list-table::
   :widths: 12 88
   :header-rows: 1

   * - Level
     - Output
   * - ``0``
     - Warnings and errors only; no progress bars
   * - ``1``
     - Normal: merge logs, timing summaries, campaign & GA phase progress,
       one-line TorchSim / TorchInductor summaries
   * - ``2``
     - Per-individual GA/init detail and per-pair NEB detail (third-party
       loggers still suppressed in HPC mode)
   * - ``3``
     - TRACE-level SCGO diagnostics

Configure root logging with :func:`~scgo.configure_logging` or set
``SCGO_LOCAL_DEV=1`` for milder third-party suppression locally.

Algorithm auto-selection
------------------------

Runners pick the optimizer automatically via
:func:`~scgo.runner_api.select_scgo_minima_algorithm`:

- ``gas_cluster`` with ≤ 2 moving atoms → ``simple`` (``simple_go.db``)
- 3 moving atoms, no adsorbate → Basin Hopping (``bh_go.db``)
- 3 atoms with adsorbate, or ≥ 4 moving atoms → Genetic Algorithm (``ga_go.db``)

Top-level GO parameters
-----------------------

Passed via ``params`` / ``go_params`` to ``run_go``, ``run_go_campaign``,
``run_go_ts``, and ``run_go_ts_campaign``:

.. list-table::
   :widths: 28 16 56
   :header-rows: 1

   * - Key
     - Default
     - Meaning
   * - ``calculator``
     - ``"MACE"``
     - ``"MACE"``, ``"UMA"``, ``"UPET"``, or ``"EMT"``
   * - ``calculator_kwargs``
     - MatPES r²SCAN + D3
     - Backend options (MACE default: ``{"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}``).
       ``dispersion_xc="r2scan"`` adds DFT-D3(BJ) on ``mace_matpes_0`` only
       (set ``None`` to disable or switch checkpoints).
       UMA uses :data:`~scgo.constants.DEFAULT_UMA_MODEL` /
       :data:`~scgo.constants.DEFAULT_UMA_TASK`; UPET uses
       :data:`~scgo.constants.DEFAULT_UPET_MODEL` /
       :data:`~scgo.constants.DEFAULT_UPET_VERSION`. See
       :doc:`/api/param_presets`.
   * - ``seed``
     - ``None``
     - Random seed (must agree with ``seed=`` / ``ts_params["seed"]``)
   * - ``n_jobs``
     - ``1``
     - Top-level CPU worker knob inherited by GA init, GA offspring, and
       validation: ``1`` sequential, ``-1`` all available CPUs, ``-2`` all but
       one (respects affinity/cgroup/SLURM), or positive ``N``
   * - ``validation_n_jobs``
     - ``None``
     - Override worker count for post-GO validation (``None`` inherits ``n_jobs``)
   * - ``fitness_strategy``
     - ``"low_energy"``
     - ``"low_energy"``, ``"high_energy"``, or ``"diversity"``
   * - ``diversity_reference_db``
     - ``None``
     - Glob pattern for reference DBs when ``fitness_strategy="diversity"``
   * - ``diversity_max_references``
     - ``100``
     - Cap on loaded reference structures for diversity scoring
   * - ``diversity_update_interval``
     - ``5``
     - Refresh diversity pool every N BH steps / GA generations
   * - ``connectivity_factor``
     - ``None``
     - Bond cutoff factor (float or element/pair dict); falls back to
       ``ClusterAdsorbateConfig`` → ``SurfaceSystemConfig`` → ``1.2``
       (:doc:`/validation_and_constraints`)
   * - ``allow_cluster_fragmentation``
     - ``False``
     - Surface-only: allow multiple core/mixed subgroups touching the slab
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - Surface-only: allow adsorbate-only subgroups on the slab and enable
       GA ``fragment_detach``
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Require each adsorbate fragment to stay internally connected
   * - ``freeze_adsorbate_internal_geometry``
     - ``False``
     - Freeze intra-fragment distances via ``FixBondLengths``
   * - ``freeze_core_geometry``
     - ``False``
     - ``*_cluster_adsorbate`` only: pin nanoparticle core via ``FixAtoms``
       and restrict moves/crossover to adsorbates (:doc:`/system_types`)
   * - ``reference_core``
     - ``None``
     - Optional ASE ``Atoms`` template for ``freeze_core_geometry=True``
       (otherwise GO relaxes one bare core seed)
   * - ``go_target_mode``
     - ``"any"``
     - ``"any"``, ``"adsorbate_repositioning"``, or
       ``"nanoparticle_restructuring"`` on ``*_cluster_adsorbate``
       (:doc:`/system_types`)
   * - ``target_point_group``
     - ``None``
     - Schoenflies group for the nanoparticle core, e.g. ``"C2v"``
       (:doc:`/system_types`, :doc:`/api/symmetry`)
   * - ``symmetry_tol``
     - ``1e-3``
     - Geometry tolerance (Å) for ``libmolsymm`` analysis
   * - ``symmetry_rmsd_max``
     - ``0.05``
     - Max RMS (Å) when re-symmetrizing a drifted bare-gas core
   * - ``surface_config``
     - ``None``
     - :class:`~scgo.surface.config.SurfaceSystemConfig` (prefer run kwarg)
   * - ``cluster_adsorbate_config``
     - ``None``
     - :class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`
   * - ``adsorbate_definition``
     - ``None``
     - Normalized core/adsorbate partition (populated from ``adsorbates=``)
   * - ``adsorbate_fragment_template``
     - ``None``
     - Reference adsorbate fragment ``Atoms`` template(s)
   * - ``validate_with_hessian``
     - ``False``
     - Run vibrational analysis on final minima
   * - ``check_hessian``
     - ``True``
     - Reject saddles during Hessian validation when enabled
   * - ``fmax_threshold``
     - ``0.05``
     - Force threshold (eV/Å) for post-GO validation
   * - ``imag_freq_threshold``
     - ``"auto"``
     - Imaginary frequency cutoff (cm⁻¹); ``"auto"`` scales ``50.0`` by
       ``min(1, sqrt(20 / mu))``
   * - ``tag_final_minima``
     - ``True``
     - Tag deduplicated final minima in optimizer databases
   * - ``optimizer_params``
     - ``simple``, ``bh``, ``ga``
     - Per-algorithm hyperparameter slots below

Optimizer slots (``optimizer_params``)
--------------------------------------

All three slots share the uniqueness keys documented in :doc:`/uniqueness`
(``energy_tolerance="auto"``, ``comparator_tol=0.05``,
``comparator_pair_cor_max="auto"``, ``comparator_n_top=None``; plus
``comparator_component_weights=None`` and ``comparator_cross_weight=1.0`` on
``ga`` and ``bh``).

``ga`` and ``bh`` also accept per-slot overrides (default ``None``, inheriting
top-level ``go_params``) for ``fitness_strategy``, ``diversity_reference_db``,
``diversity_max_references``, ``diversity_update_interval``,
``enforce_adsorbate_subgraph_integrity``,
``freeze_adsorbate_internal_geometry``, ``freeze_core_geometry``, and
``go_target_mode``.

Genetic algorithm (``optimizer_params["ga"]``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 30 16 54
   :header-rows: 1

   * - Key
     - Default
     - Meaning
   * - ``optimizer``
     - ``"FIRE"``
     - ASE local optimizer name or class (when not using TorchSim)
   * - ``population_size``
     - ``"auto"``
     - Population size per generation (:doc:`/search_effort`)
   * - ``niter``
     - ``"auto"``
     - Number of generations (:doc:`/search_effort`)
   * - ``niter_local_relaxation``
     - ``"auto"``
     - Local relaxation step cap per candidate (floored at ``400`` on surfaces;
       :doc:`/search_effort`)
   * - ``fmax``
     - ``0.05``
     - Local relaxation force convergence (eV/Å)
   * - ``vacuum``
     - ``10.0``
     - Vacuum padding around gas clusters (Å)
   * - ``mutation_probability``
     - ``0.4``
     - Baseline probability of mutating each offspring
   * - ``offspring_fraction``
     - ``0.5``
     - Fraction of population generated per generation
   * - ``use_adaptive_mutations``
     - ``True``
     - Adapt operator weights and mutation strengths across generations
   * - ``early_stopping_niter``
     - ``10``
     - Stop after N stagnant generations
   * - ``stagnation_trigger`` / ``stagnation_full_trigger``
     - ``4`` / ``8``
     - Stagnant generations before adaptive boost / full burst
   * - ``aggressive_burst_multiplier`` / ``max_mutation_probability``
     - ``1.8`` / ``0.65``
     - Stagnation mutation-rate multiplier and cap
   * - ``n_jobs_population_init`` / ``n_jobs_offspring``
     - ``None``
     - Stage worker overrides (``None`` inherits top-level ``n_jobs``;
       :func:`~scgo.param_presets.get_torchsim_ga_params` sets ``n_jobs=-2``)
   * - ``previous_search_glob``
     - ``"**/*.db"``
     - Glob pattern for discovering prior searches during population init
   * - ``batch_size``
     - ``None``
     - TorchSim GPU relaxer wave size (``None`` feeds the full in-flight batch)
   * - ``relaxer``
     - ``None``
     - Pre-built ``TorchSimBatchRelaxer`` (declarative presets leave ``None``
       so ``ga_go`` builds a single weight-sharing relaxer lazily)
   * - ``torchsim_params``
     - ``None``
     - Dict forwarded to ``build_torchsim_relaxer`` (MLIP presets pass
       ``{"autobatcher": True}``)
   * - ``ga_adaptive_retry_enabled``
     - ``True``
     - Adapt per-generation offspring retry cap from wave acceptance rate
   * - ``ga_retry_floor_multiplier`` / ``ga_retry_ceiling_multiplier``
     - ``4`` / ``15``
     - Bounds on the adaptive offspring retry multiplier (``>= 1``)
   * - ``write_timing_json`` / ``detailed_timing``
     - ``False`` / ``False``
     - Write ``{run_dir}/timing.json`` (and per-generation rows)

Basin hopping (``optimizer_params["bh"]``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 30 16 54
   :header-rows: 1

   * - Key
     - Default
     - Meaning
   * - ``optimizer``
     - ``"FIRE"``
     - Local optimizer in ``get_default_params()`` (raw ``bh_go`` uses ``"LBFGS"``)
   * - ``niter`` / ``niter_local_relaxation``
     - ``"auto"`` / ``"auto"``
     - Hop count and per-move relaxation step budget (:doc:`/search_effort`)
   * - ``fmax``
     - ``0.05``
     - Local relaxation force convergence (eV/Å)
   * - ``temperature``
     - ``"auto"``
     - Metropolis scale (eV; ``"auto"`` tracks EMA of ``|ΔE|`` in ``[0.02, 5.0]``)
   * - ``dr``
     - ``"auto"``
     - Max step size (Å; ``"auto"`` starts at ``0.25 * d_cov`` and adapts toward ~45% acceptance)
   * - ``move_fraction`` / ``move_strategy``
     - ``0.3`` / ``"random"``
     - Fraction of atoms displaced and move strategy
   * - ``deduplicate``
     - ``True``
     - End-of-run BH uniqueness filter (campaign filter still runs)
   * - ``write_timing_json`` / ``detailed_timing``
     - ``False`` / ``False``
     - Write ``{run_dir}/timing.json`` (and per-step rows)
   * - ``n_slab``
     - ``0``
     - Leading slab atom count (inferred automatically from ``surface_config``)

Simple (``optimizer_params["simple"]``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Used for 1–2 atom ``gas_cluster`` runs only: ``optimizer="FIRE"``,
``fmax=0.05``, ``niter_local_relaxation="auto"``, ``niter=1`` (reserved), plus
the four base uniqueness keys.

See also
--------

- :doc:`/ts_and_neb` — TS parameters, pair selection, NEB gates, and Hessians
- :doc:`/surface_slab_guide` — Slab presets and ``SurfaceSystemConfig`` options
- :doc:`/validation_and_constraints` — Connectivity cutoffs and constraints
- :doc:`/uniqueness` — Deduplication rules and comparator knobs
- :doc:`/api/param_presets` — Preset builders and model identifiers
