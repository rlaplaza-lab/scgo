Runners and campaigns
=====================

High-level entry points for global optimization, transition-state search, and
multi-composition campaigns. Parameter merge rules live in :doc:`/parameters`;
on-disk directory layouts and timing JSON live in :doc:`/output_layout`;
end-to-end recipes live in :doc:`/quickstart`.

Main runners
------------

.. list-table::
   :widths: 38 62
   :header-rows: 1

   * - Function
     - Returns / behavior
   * - ``run_go(...)``
     - ``list[tuple[float, Atoms]]`` — optimize one composition
   * - ``run_ts_search(...)``
     - ``list[dict[str, Any]]`` — locate transition states for one composition
   * - ``run_go_ts(...)``
     - ``dict[str, Any]`` — run GO then TS for one composition
   * - ``run_go_campaign(...)``
     - ``dict[str, list[tuple[float, Atoms]]]`` — optimize multiple compositions
       keyed by ``path_key`` (failed compositions are logged as ``[]``)
   * - ``run_ts_campaign(...)``
     - ``dict[str, list[dict[str, Any]]]`` — TS search across compositions
   * - ``run_go_ts_campaign(...)``
     - ``dict[str, dict[str, Any]]`` — GO + TS across compositions

Every runner requires ``system_type`` as a call argument (see
:doc:`/system_types`) and treats ``output_dir`` as the shared campaign root.
``run_go`` and ``run_go_campaign`` also accept a pre-warmed
``calculator_for_global_optimization`` (keyword immediately after
``output_dir``) to reuse one calculator across compositions.

Composition and seed helpers
----------------------------

- ``build_one_element_compositions(element, min_atoms, max_atoms)``
- ``build_two_element_compositions(el1, el2, min_atoms, max_atoms)``
- ``parse_composition_arg(comp_str)`` — compact formulas (``"Pt5"``,
  ``"HO2Ru9W2"``) or comma-separated symbols (``"Pt,Pt,Au"``)
- ``resolve_workflow_seed(*, seed_kw, go_params, ts_params)``
- ``log_go_ts_summary(logger, summary, *, wall_time_s=None)``

``scgo.runner_api`` is the public facade; implementation modules live in
:doc:`/api/runners`.

Module reference
----------------

.. automodule:: scgo.runner_api
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*
