Cluster initialization
======================

Gas-phase and deposition workflows build starting structures through
:mod:`scgo.initialization` (used by the GA via ``ClusterStartGenerator``,
default ``mode="smart"``).

Initialization modes
--------------------

Pass ``mode`` to :func:`~scgo.initialization.create_initial_cluster` or
``init_mode`` on :class:`~scgo.surface.config.SurfaceSystemConfig`:

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Mode
     - Behavior
   * - ``smart`` (default)
     - Weighted four-tier mix across ``exact`` reuse of prior same-formula
       minima (stripped of stale tags/calculators/PBC and stamped
       ``scgo_reused_from_previous_search``), ``template``, ``seed+growth``,
       and ``random_spherical``. Reserves at least 25% of slots
       (``NON_TEMPLATE_MIN_FRACTION``) for non-template candidates.
   * - ``seed+growth``
     - Boltzmann-sampled growth from prior ``*.db`` searches (falls back to
       random-seed growth → ``random_spherical``). Under
       ``target_point_group``, grows in Wyckoff orbits and rescues small seeds
       via coset replication.
   * - ``random_spherical``
     - Iterative random placement (~65% mass-biased via
       ``MASS_FIRST_PLACEMENT_PROB``, ~35% exploratory) with clash and
       connectivity checks.
   * - ``template``
     - Classic polyhedra at magic sizes (± ``MAGIC_NUMBER_TOLERANCE``, default
       ``2``, with alloy homotop variants) plus Wyckoff point-group seeds
       (``symmetry:<PG>``), falling back to ``random_spherical``.

Key invariants:

- **Atom ordering:** :func:`~scgo.initialization.geometry_helpers.reorder_cluster_to_composition`
  enforces one canonical ``.numbers`` order per composition so GA
  cut-and-splice aligns indices cleanly.
- **Reproducibility:** Batch init derives per-structure RNG seeds so serial and
  parallel workers match.
- **Steric/bond checks:** Uses ``BLMIN_RATIO_DEFAULT`` (``0.7``), the ``0.4``
  prefilter hard cap, and ``connectivity_factor`` (default ``1.2``;
  :doc:`/validation_and_constraints`).

Module reference
----------------

.. automodule:: scgo.initialization
   :members:
   :show-inheritance:
   :exclude-members: initialization_config

.. automodule:: scgo.initialization.initialization_config
   :members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.initialization.geometry_helpers.reorder_cluster_to_composition

.. autoclass:: scgo.initialization.geometry_helpers.ClusterExtent
   :members:
