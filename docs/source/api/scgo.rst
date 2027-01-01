Top-level API
=============

Symbols re-exported directly from ``scgo`` (``scgo.__all__``). Most belong to
dedicated subpages linked below:

- **Runners & campaigns** (:doc:`/api/runner_api`): ``run_go``,
  ``run_go_campaign``, ``run_ts_search``, ``run_ts_campaign``, ``run_go_ts``,
  ``run_go_ts_campaign``, ``build_one_element_compositions``,
  ``build_two_element_compositions``, ``parse_composition_arg``,
  ``resolve_workflow_seed``, ``select_scgo_minima_algorithm``
- **Presets** (:doc:`/api/param_presets`): ``get_default_params``,
  ``get_testing_params``, ``get_torchsim_ga_params``,
  ``get_low_effort_torchsim_ga_params``, ``get_diversity_params``,
  ``get_high_energy_params``, ``get_ts_search_params``,
  ``get_low_effort_ts_search_params``
- **Algorithms & init** (:doc:`/api/algorithms`, :doc:`/api/initialization`):
  ``ga_go``, ``bh_go``, ``create_initial_cluster``,
  ``generate_template_structure``, ``validate_cluster_structure``
- **Configs & types** (:doc:`/api/surface`, :doc:`/api/cluster_adsorbate`,
  :doc:`/api/system_types`): ``SurfaceSystemConfig``,
  ``ClusterAdsorbateConfig``, ``SystemType``, ``CompositionInput``,
  ``combine_core_adsorbate``, ``place_fragment_on_cluster``,
  ``relax_metal_cluster_with_adsorbate``, ``attach_fix_bond_lengths``
- **Exceptions** (:doc:`/api/exceptions`): ``SCGOError``,
  ``SCGOConfigurationError``, ``SCGOValidationError``, ``SCGODatabaseError``,
  ``SCGOFileError``, ``SCGORuntimeError``, ``DatabaseSetupError``

Direct top-level helpers and metadata
-------------------------------------

.. autofunction:: scgo.configure
.. autofunction:: scgo.configure_logging
.. autofunction:: scgo.get_logger
.. autofunction:: scgo.is_true_minimum
.. autofunction:: scgo.perform_local_relaxation
.. autofunction:: scgo.setup_database
.. autofunction:: scgo.load_previous_run_results
.. autofunction:: scgo.load_reference_structures
.. autofunction:: scgo.make_graphite_surface_config
.. autofunction:: scgo.make_graphene_surface_config
.. autofunction:: scgo.make_defected_graphite_surface_config
.. autofunction:: scgo.make_n_doped_graphite_surface_config
.. autofunction:: scgo.get_ts_search_params
.. autofunction:: scgo.get_system_path_key
.. autofunction:: scgo.get_cluster_formula
.. autofunction:: scgo.get_ordered_formula
.. autofunction:: scgo.run_go_ts

Model lists and version
-----------------------

.. autodata:: scgo.AVAILABLE_MACE_MODELS
.. autodata:: scgo.AVAILABLE_UMA_MODELS
.. autodata:: scgo.AVAILABLE_UPET_MODELS
.. autodata:: scgo.__version__
