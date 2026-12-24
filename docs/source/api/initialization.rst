Cluster initialization
========================

Gas-phase and deposition workflows build starting structures through
:mod:`scgo.initialization`. The GA population uses the same engine via
``ClusterStartGenerator`` (``smart`` mode by default).

Initialization modes
--------------------

Pass ``mode`` to :func:`~scgo.initialization.create_initial_cluster` or
``init_mode`` on :class:`~scgo.surface.config.SurfaceSystemConfig` for surface
deposition:

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Mode
     - Behavior
   * - ``smart`` (default)
     - Weighted four-tier allocation across ``exact`` reuse of prior
       same-formula minima, ``template``, ``seed+growth``, and
       ``random_spherical`` (log-scaled proportional slot targets with
       guarantees and caps in batches; weighted probabilistic selection for
       single structures). Exact-match reuse rebuilds clean ``Atoms``
       coordinates—stripping stale database tags, calculators, and PBC—before
       recentering in the fresh cubic cell and stamping
       ``scgo_reused_from_previous_search`` provenance. Batch generation
       discovers candidates once and assigns per-structure seeds for
       reproducible parallel runs.
   * - ``seed+growth``
     - Grow from low-energy candidates in prior ``*.db`` searches (Boltzmann
       sampling by composition counts). Chain: DB combine+grow → random-seed
       growth → ``random_spherical`` when earlier stages yield no suitable
       structure. When ``target_point_group`` is set, compatible seeds aligned
       in the Cotton frame grow in ``target_point_group`` Wyckoff orbits,
       small low-symmetry seeds (including ``C1`` seeds and relaxed dimers)
       are rescued via Wyckoff coset replication (plus optional Wyckoff
       completion), and incompatible seeds are discarded.
   * - ``random_spherical``
     - Iterative random placement with clash and connectivity checks; retries
       relax placement radii within user bounds.
   * - ``template``
     - Classic polyhedra at magic sizes (± ``MAGIC_NUMBER_TOLERANCE``, default
       2, with deterministic tie-breaking, coordination-balanced core-shell
       alloy placement by default, and validated Janus/inverted/random homotop
       variants on exact multi-element templates) plus one Wyckoff-assembled
       seed per selected finite point group (``symmetry:<PG>``). Discovery uses order ≥2 (order ≥4 above 24
       atoms) and a high-yield allowlist above 48 atoms. Explicit
       ``symmetry:<PG>`` still accepts any finite group molsymm can plan with
       bounded L-BFGS-B packing fallback. Under ``target_point_group``, only
       PG-compliant exact polyhedra (including center-singleton alloys) and
       ``symmetry:<target_point_group>`` are retained. Falls back to
       ``random_spherical`` when nothing usable is produced.

Template slot reserve
---------------------

In ``smart`` mode, polyhedra and Wyckoff templates share a capped template
budget. At least 25% of the init population
(``NON_TEMPLATE_MIN_FRACTION``) stays open for seed, exact-match, and random
slots so a large Wyckoff catalog cannot fill every seat.

Atom ordering (multi-element GA)
--------------------------------

Cut-and-splice needs identical per-index atomic numbers, not only the same
composition. SCGO keeps the campaign composition list as the symbol order,
then reorders validated structures with
:func:`~scgo.initialization.geometry_helpers.reorder_cluster_to_composition`
(also on GA insert). One composition batch therefore shares one ``.numbers``
vector.

Placement order and diversity
-----------------------------

For ``random_spherical`` and seed growth, atoms are added one at a time. Each
attempt samples the order: mass-biased (~65%, heavier elements first) or
exploratory (~35%, mixed strategies). The bias is
``MASS_FIRST_PLACEMENT_PROB`` in
:mod:`scgo.initialization.initialization_config` (not a GO preset knob).

Reproducibility
---------------

Placement uses one ``numpy.random.Generator``. Pass ``rng`` to
:func:`~scgo.initialization.create_initial_cluster`, or set ``seed`` on
``run_go`` / ``run_go_campaign``. Batch init derives per-structure seeds so
serial and parallel workers match. Campaigns draw one seed per composition and
skip failures without aborting the scan. Keep ``seed=``, ``go_params['seed']``,
and ``ts_params['seed']`` the same when more than one is set.

Connectivity and steric checks
------------------------------

- ``connectivity_factor`` (default ``1.2``) is the bond cutoff. It accepts a
  float or a per-element/pair dict (see :doc:`/validation_and_constraints`).
- Clash checks use ``BLMIN_RATIO_DEFAULT`` (``0.7``). The prefilter uses the
  ``0.4`` hard cap. Placement lengths target the covalent sum.

Difficult stoichiometries (e.g. O-rich oxides) may fail initialization; filter
composition scans or relax ``connectivity_factor`` / placement parameters rather
than expecting every binary grid point to succeed.

Module reference
----------------

.. automodule:: scgo.initialization
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: initialization_config

.. automodule:: scgo.initialization.initialization_config
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.initialization.geometry_helpers.reorder_cluster_to_composition

.. autoclass:: scgo.initialization.geometry_helpers.ClusterExtent
   :members:
   :undoc-members:

