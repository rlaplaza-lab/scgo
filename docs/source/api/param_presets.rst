Parameter Presets
==================

GO (``params`` / ``go_params``) and TS (``ts_params``) dicts. Merge rules:
:doc:`/parameters`.

Preset Functions
----------------

**Global Optimization:**

.. list-table:: GO Presets
   :widths: 35 65

   * - ``get_testing_params()``
     - Fast EMT-based parameters for testing (``calculator="EMT"``, small ``niter`` / ``population_size`` everywhere)
   * - ``get_default_params()``
     - Canonical MACE production defaults (baseline for GO merge)
   * - ``get_minimal_ga_params(seed, model_name)``
     - Compact GA parameters derived from ``get_default_params()`` (sequential ``n_jobs=1`` by default; easier to debug)
   * - ``get_torchsim_ga_params(*, system_type, surface_config, seed, model_name)``
     - Declarative MACE GA stack (``ga["relaxer"] = None``, ``ga["torchsim_params"] = {"autobatcher": True}``; ``ga_go`` lazily builds a single weight-sharing ``TorchSimBatchRelaxer``). Requires ``scgo[mace]``. For surface types stamps top-level ``surface_config`` only.
   * - ``get_low_effort_torchsim_ga_params(*, system_type, surface_config, seed, model_name)``
     - Reduced-budget (~25%) variant of ``get_torchsim_ga_params`` for demos and CI. Same declarative calculator and lazy TorchSim config; ~25% GA budget; sequential; no early stopping or timing JSON. ``gas_cluster_adsorbate`` sets local relaxation to 200 steps; surface types explicitly set local relaxation to 400 steps (``SURFACE_GA_MIN_LOCAL_RELAX_STEPS``).
   * - ``get_low_effort_upet_ga_params(*, system_type, surface_config, seed, model_name, version)``
     - Reduced-budget (~25%) UPET GO. Declarative ``ga["relaxer"] = None`` + ``ga["torchsim_params"] = {"autobatcher": True}`` so ``ga_go`` lazily builds a single weight-sharing UPET ``TorchSimBatchRelaxer`` matching ``model_name`` / ``version``; sequential; same 400-step surface local relaxation budget.
   * - ``get_low_effort_uma_ga_params(*, system_type, surface_config, seed, model_name, uma_task)``
     - Reduced-budget (~25%) UMA GO. Declarative ``ga["relaxer"] = None`` + ``ga["torchsim_params"] = {"autobatcher": True}`` so ``ga_go`` lazily builds a single weight-sharing FairChem ``TorchSimBatchRelaxer`` matching ``model_name`` / ``uma_task``; sequential; same 400-step surface local relaxation budget. (UMA is omitted from Kaggle and scheduled Modal GPU CI runs; opt in via ``include_uma=true`` on manual Modal dispatch.)
   * - ``get_default_uma_params()``
     - Default UMA (fairchem) parameters with auto local-step budget
   * - ``get_uma_ga_benchmark_params(seed, *, model_name, uma_task)``
     - Declarative UMA + TorchSim autobatcher parameters for benchmarking campaigns (``ga["relaxer"] = None``, ``ga["torchsim_params"] = {"autobatcher": True}``)
   * - ``get_default_upet_params()``
     - Default UPET (metatomic) parameters. Requires ``scgo[upet]``.
   * - ``get_upet_ga_benchmark_params(seed, *, model_name, version)``
     - Declarative UPET + TorchSim autobatcher parameters for benchmarking campaigns (``ga["relaxer"] = None``, ``ga["torchsim_params"] = {"autobatcher": True}``)
   * - ``get_diversity_params(reference_db_glob, max_references, update_interval)``
     - Bias exploration toward diverse structures (``fitness_strategy="diversity"``)
   * - ``get_high_energy_params()``
     - Bias exploration toward high-energy structures (BH Metropolis scale raised)

**Transition State Search:**

.. list-table:: TS Presets
   :widths: 35 65

   * - ``get_ts_search_params(calculator, calculator_kwargs, *, system_type, surface_config, seed, ts_target_mode, freeze_core_geometry)``
     - Full flat TS dict for one ``system_type`` (NEB, calculator, pairing). Requires ``system_type``; surfaces also require ``surface_config``. Default calculator ``"MACE"``. Baseline for TS merge.
   * - ``get_low_effort_ts_search_params(calculator, calculator_kwargs, *, system_type, surface_config, seed, max_pairs, ts_target_mode, freeze_core_geometry)``
     - Reduced-budget variant for demos and CI. Every NEB physics and convergence knob (including ``neb_steps="auto"`` / ``torchsim_max_steps="auto"``) is inherited unchanged; only ``max_pairs`` is capped (default ``6``) and timing JSON export is off. Covers MACE, UMA, and UPET uniformly via its ``calculator`` arguments — there is no separate per-calculator TS wrapper.
   * - ``get_ts_defaults(system_type)``
     - NEB knob defaults for one system type (used internally by :func:`~scgo.param_presets.get_ts_search_params`; prefer ``get_ts_search_params`` in user code)

.. note::
   Canonical signatures are rendered by the ``automodule`` block below; the
   summary above is a convenience view.

Parameter reference
-------------------

See :doc:`/parameters` for the full GO, TS, surface, and adsorbate parameter tables.

Available Models
----------------

Preset checkpoints live in ``scgo.constants``. Import those names instead of copying the strings.

.. autodata:: scgo.constants.DEFAULT_UMA_MODEL
.. autodata:: scgo.constants.DEFAULT_UMA_TASK
.. autodata:: scgo.constants.DEFAULT_UPET_MODEL
.. autodata:: scgo.constants.DEFAULT_UPET_VERSION

**MACE models:** ``"mace_matpes_0"`` (default, r²SCAN + DFT-D3(BJ)), ``"mace_mp_small"`` (MP-0 small), ``"mace_mp_0b_small"`` (MP-0b Agnesi small), ``"mace_mpa_medium"``, ``"mace_off_small"``. ``dispersion_xc="r2scan"`` is valid only for ``mace_matpes_0``. MACE-OFF already includes dispersion. Set ``dispersion_xc=None`` when switching off the MatPES checkpoint.

**UMA models:** :data:`scgo.constants.DEFAULT_UMA_MODEL` (preset, task :data:`scgo.constants.DEFAULT_UMA_TASK`, RPBE+D3 already in the labels), ``"uma-s-1p2"``, ``"uma-s-1p1"``, ``"uma-m-1p1"``, ``"uma-s-1p2p1-ft-d4rev"`` (task ``omol`` only; dispersion is inside the checkpoint), ``"uma-s-1p2p1-ft-r2scan"`` (task ``omat`` only). The r²SCAN fine-tune is non-magnetic, and SCGO does not attach DFT-D3 to it. Do not use it for cohesive energies or magnetic systems.

**UPET models:** :data:`scgo.constants.DEFAULT_UPET_MODEL` (preset, version :data:`scgo.constants.DEFAULT_UPET_VERSION`), ``"pet-mad-xs"``, ``"pet-oam-xl"``, ``"pet-omat-s"``, ``"pet-spice-s"``

Usage Examples
--------------

**Start from a preset:**

.. code-block:: python

   from scgo.param_presets import get_default_params

   params = get_default_params()
   params["calculator_kwargs"]["model_name"] = "mace_mp_small"
   params["calculator_kwargs"]["dispersion_xc"] = None
   params["optimizer_params"]["ga"]["population_size"] = 100

**Build TS params:**

.. code-block:: python

   from scgo import make_graphite_surface_config
   from scgo.param_presets import get_ts_search_params

   surface_config = make_graphite_surface_config(slab_layers=3)

   ts_params = get_ts_search_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
   )
   ts_params["max_pairs"] = 20
   ts_params["neb_n_images"] = 7

**Combined GO + TS:**

.. code-block:: python

   from scgo import make_graphite_surface_config
   from scgo.param_presets import get_torchsim_ga_params, get_ts_search_params

   surface_config = make_graphite_surface_config(slab_layers=3)

   go_params = get_torchsim_ga_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
   )

   ts_params = get_ts_search_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
   )

**Low-effort GO + TS (demos, examples, CI):**

Same physics, ~25% of the budget. This is what every script in ``examples/``
and the Kaggle / Modal GPU CI suites use, so the two cannot drift apart.

.. code-block:: python

   from scgo import (
       get_low_effort_torchsim_ga_params,
       get_low_effort_ts_search_params,
       make_graphite_surface_config,
   )

   surface_config = make_graphite_surface_config()

   go_params = get_low_effort_torchsim_ga_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
   )

   ts_params = get_low_effort_ts_search_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
   )
   # max_pairs defaults to 6 in get_low_effort_ts_search_params (override here or via max_pairs=...).
   ts_params["max_pairs"] = 6

``get_low_effort_ts_search_params`` already covers MACE, UMA, and UPET uniformly
via its ``calculator`` / ``calculator_kwargs`` arguments. There is no separate
per-calculator TS wrapper.

**Low-effort UPET GO:**

.. code-block:: python

   from scgo import (
       get_low_effort_upet_ga_params,
       get_low_effort_ts_search_params,
       make_graphite_surface_config,
   )
   from scgo.constants import DEFAULT_UPET_MODEL, DEFAULT_UPET_VERSION

   surface_config = make_graphite_surface_config()

   go_params = get_low_effort_upet_ga_params(
       system_type="surface_cluster",
       surface_config=surface_config,
       seed=42,
       model_name=DEFAULT_UPET_MODEL,
       version=DEFAULT_UPET_VERSION,
   )

See :doc:`/quickstart` for complete workflow examples and :doc:`/parameters` for the full parameter list.

Module Reference
----------------

.. automodule:: scgo.param_presets
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: TS_DEFAULTS_BY_SYSTEM_TYPE
