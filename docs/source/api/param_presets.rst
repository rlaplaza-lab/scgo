Parameter presets
=================

Builders for GO (``params`` / ``go_params``) and TS (``ts_params``) dicts.
All four MLIP presets (``get_torchsim_ga_params``,
``get_low_effort_torchsim_ga_params``, ``get_ts_search_params``,
``get_low_effort_ts_search_params``) cover MACE, UMA, and UPET uniformly via
``calculator`` and ``calculator_kwargs``.

Full key tables live in :doc:`/parameters` and :doc:`/ts_and_neb`; usage
examples live in :doc:`/quickstart` and ``examples/``.

Preset summary
--------------

.. list-table::
   :widths: 38 62
   :header-rows: 1

   * - Function
     - Purpose
   * - ``get_testing_params()``
     - Tiny EMT budget for quick local tests
   * - ``get_default_params(...)``
     - Canonical GO baseline (MACE MatPES r²SCAN + DFT-D3 by default)
   * - ``get_torchsim_ga_params(...)``
     - Declarative TorchSim GA (``effort="auto"`` or fixed ``50×10×200`` ``"benchmark"``; ``n_jobs=-2``)
   * - ``get_low_effort_torchsim_ga_params(...)``
     - ~25% budget MLIP GA used by ``examples/`` and GPU CI (``n_jobs=1``)
   * - ``get_diversity_params(...)``
     - Diversity-biased GO (``fitness_strategy="diversity"``)
   * - ``get_high_energy_params()``
     - High-energy exploration preset
   * - ``get_ts_search_params(...)``
     - Full flat TS/NEB dict for one ``system_type`` (TS merge baseline)
   * - ``get_low_effort_ts_search_params(...)``
     - Production NEB physics with ``max_pairs=6`` and timing JSON off
   * - ``get_ts_defaults(system_type)``
     - Per-system-type NEB defaults (used internally by ``get_ts_search_params``)

Available models
----------------

Import default checkpoint constants from ``scgo.constants`` instead of
hard-coding strings:

.. autodata:: scgo.constants.DEFAULT_UMA_MODEL
.. autodata:: scgo.constants.DEFAULT_UMA_TASK
.. autodata:: scgo.constants.DEFAULT_UPET_MODEL
.. autodata:: scgo.constants.DEFAULT_UPET_VERSION

- **MACE:** ``"mace_matpes_0"`` (default, r²SCAN + DFT-D3(BJ)),
  ``"mace_mp_small"``, ``"mace_mp_0b_small"``, ``"mace_mpa_medium"``,
  ``"mace_off_small"`` (already includes dispersion). ``dispersion_xc="r2scan"``
  is valid for ``mace_matpes_0`` only; set ``dispersion_xc=None`` for other
  checkpoints.
- **UMA:** :data:`scgo.constants.DEFAULT_UMA_MODEL` (task
  :data:`scgo.constants.DEFAULT_UMA_TASK`, RPBE+D3 built in),
  ``"uma-s-1p2"``, ``"uma-s-1p1"``, ``"uma-m-1p1"``,
  ``"uma-s-1p2p1-ft-d4rev"`` (``omol`` only), ``"uma-s-1p2p1-ft-r2scan"``
  (``omat`` only, non-magnetic, no D3).
- **UPET:** :data:`scgo.constants.DEFAULT_UPET_MODEL` (version
  :data:`scgo.constants.DEFAULT_UPET_VERSION`), ``"pet-mad-xs"``,
  ``"pet-oam-xl"``, ``"pet-omat-s"``, ``"pet-spice-s"``.

Module reference
----------------

.. automodule:: scgo.param_presets
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: TS_DEFAULTS_BY_SYSTEM_TYPE
