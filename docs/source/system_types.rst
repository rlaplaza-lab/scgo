System types
============

SCGO composes every workflow from up to three structural parts—ordered in each
``Atoms`` object as ``[slab | core | adsorbate]``:

- **Slab**: periodic substrate underneath (fixed bottom layers, optional mobile top layers)
- **Cluster (core)**: nanoparticle being globally optimized
- **Adsorbate**: one or more molecular fragments on the cluster or slab

Pass ``system_type`` as a keyword argument to ``run_*`` (never inside
``go_params``, ``ts_params``, or ``optimizer_params`` slots). The policy API
lives in :doc:`/api/system_types`.

The six system types
--------------------

.. list-table::
   :widths: 26 24 22 28
   :header-rows: 1

   * - ``system_type``
     - Required inputs
     - Composition arg
     - Moving atoms
   * - ``gas_cluster``
     - —
     - Cluster (e.g. ``"Pt5"``)
     - Cluster in vacuum
   * - ``surface_cluster``
     - ``surface_config``
     - Cluster
     - Cluster (+ mobile slab layers)
   * - ``gas_cluster_adsorbate``
     - ``adsorbates``
     - Cluster core
     - Cluster + adsorbates
   * - ``surface_cluster_adsorbate``
     - ``surface_config``, ``adsorbates``
     - Cluster core
     - Cluster + adsorbates (+ mobile slab layers)
   * - ``surface``
     - ``surface_config`` (with mobile top layers)
     - ``[]`` (empty)
     - Top slab layers only
   * - ``surface_adsorbate``
     - ``surface_config``, ``adsorbates``
     - ``[]`` (empty)
     - Top slab layers + adsorbates

How system type changes search behavior
---------------------------------------

Each ``system_type`` selects a :class:`~scgo.system_types.SystemPolicy` that
configures:

- **Validation & connectivity:** Gas types require one connected component;
  surface types validate slab contact, penetration, and optional fragmentation
  or detachment toggles (:doc:`/validation_and_constraints`).
- **Uniqueness:** Moving atoms are split into role blocks (``mobile_slab``,
  ``deposit``, ``adsorbate``) with type-aware weights and minimum-image
  wrapping on slabs (:doc:`/uniqueness`).
- **GA operators:** Adsorbate systems tag the core/slab as ``0`` and each
  fragment as ``1..N`` so cut-and-splice and mutations preserve intact
  fragments. Multimetallic compositions automatically add ``permutation`` and
  ``shell_swap`` operators; bare ``surface`` and ``surface_adsorbate`` add
  ``anisotropic_rattle``; ``allow_adsorbate_surface_detachment=True`` adds
  ``fragment_detach``.
- **Adsorbate site sampling:** Placement stratifies across top, bridge, and
  hollow sites (including Voronoi-ridge bridges on open facets like ``fcc(110)``
  and unoccluded-atom fallback on stepped facets like ``fcc(211)``), with
  inverse-frequency element stratification on alloys.
- **NEB & pair selection:** Surface types enable minimum-image interpolation
  and periodic lattice-image remapping; pair selection and pre-screen gates
  adapt per system type (:doc:`/ts_and_neb`).

Mechanism targeting and rigid-core mode
---------------------------------------

Default ``gas_cluster_adsorbate`` and ``surface_cluster_adsorbate`` runs
(``go_target_mode="any"``, ``ts_target_mode="any"``,
``freeze_core_geometry=False``) sample both adsorbate motion and metal-core
rearrangement. Opt-in modes separate the two:

- ``go_target_mode`` / ``ts_target_mode``:

  - ``"adsorbate_repositioning"`` biases GA toward multi-site adsorbate
    sampling and restricts TS pairing and post-NEB saddle acceptance to
    adsorbate hops.
  - ``"nanoparticle_restructuring"`` boosts core-shape GA operators and
    rejects adsorbate-dominated saddles.
  - Basin hopping accepts ``"any"``, or ``"adsorbate_repositioning"`` paired
    with ``freeze_core_geometry=True``.

- ``freeze_core_geometry=True`` (with optional ``reference_core``): pins the
  nanoparticle core via ``FixAtoms`` across GO and NEB. When ``reference_core``
  is omitted, GO relaxes one canonical bare core seed and reuses its
  coordinates; standalone ``run_ts_search`` polishes flexible-core endpoints
  onto the frozen core frame.

Point-group symmetry
--------------------

Set ``target_point_group`` (e.g. ``"C2v"``), ``symmetry_tol``, and
``symmetry_rmsd_max`` in ``go_params`` to constrain a nanoparticle **core**
using ``libmolsymm``:

- **Bare** ``gas_cluster``: exact asymmetric-unit enforcement through
  initialization, moves, and local relaxation.
- **Supported or adsorbate cluster types:** symmetric initialization plus
  validation; soft modes may break symmetry after relaxation and record
  ``point_group_broken``.
- ``surface`` / ``surface_adsorbate``: point-group keys are ignored.

Even without ``target_point_group``, gas-phase ``smart`` initialization seeds
selected finite point groups via Wyckoff templates. See :doc:`/api/symmetry`
and :doc:`/api/initialization`.
