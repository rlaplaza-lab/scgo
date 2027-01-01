Surface slabs for global optimization
=====================================

Build graphene and graphite substrates (pristine, vacancy-defected, or N-doped)
and configure cluster deposition or slab-top global optimization. See
:doc:`/api/surface` for the full API reference.

.. note::

   All slabs use 2D slab periodic boundary conditions—periodic in-plane and
   open along the surface normal (default ``z``, ``pbc=(True, True, False)``).
   :class:`~scgo.surface.config.SurfaceSystemConfig` normalizes passed slabs
   and raises if no periodic dimension is present.

Choosing a substrate
--------------------

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - Slab preset
     - Description
   * - :func:`~scgo.make_graphite_surface_config`
     - Pristine Bernal AB HOPG graphite (default 5×5 × 3 layers, 150 C, 30 Å vacuum, 3.35 Å interlayer spacing)
   * - :func:`~scgo.make_graphene_surface_config`
     - Pristine monolayer graphene (default 5×5, 36.7 Å cell height); pass ``monovacancy=True`` for a central vacancy (with optional ``reconstruct=True``)
   * - :func:`~scgo.make_defected_graphite_surface_config`
     - HOPG graphite with ``n_vacancies`` top-layer carbon vacancies
   * - :func:`~scgo.make_n_doped_graphite_surface_config`
     - HOPG graphite with ``n_dopants`` top-layer nitrogen substitutions

All presets default to ``fix_all_slab_atoms=False`` with
``n_relax_top_slab_layers=1``, Bernal AB stacking shift ``(2*a1 + a2) / 3``
centered by ``vacuum / 2`` along ``z``, and ``max_placement_attempts=1000``.
Vacancy presets default ``defect_bias_probability=0.5``; pristine and N-doped
presets default ``0.0``.

Pristine and defective slabs
----------------------------

.. code-block:: python

   from scgo import (
       run_go,
       make_graphite_surface_config,
       make_graphene_surface_config,
       make_defected_graphite_surface_config,
       make_n_doped_graphite_surface_config,
   )
   from scgo.param_presets import get_default_params

   # Pristine HOPG graphite or smaller monolayer graphene
   graphite_cfg = make_graphite_surface_config()
   graphene_cfg = make_graphene_surface_config(nx=4, ny=4, cell_height=18.0)

   # Defective / doped variants
   vac_graphite = make_defected_graphite_surface_config(n_vacancies=1, seed=42)
   vac_graphene = make_graphene_surface_config(
       nx=4, ny=4, monovacancy=True, reconstruct=True, reconstruction_shift=0.10
   )
   n_doped = make_n_doped_graphite_surface_config(n_dopants=2, seed=42)

   results = run_go(
       "Pt5",
       params=get_default_params(),
       seed=42,
       surface_config=graphite_cfg,
       system_type="surface_cluster",
   )

Vacancy builders record defect metadata on ``cfg.slab.info`` for deposition:

- ``vacancies_cartesian_angstrom``: list of Cartesian positions (Å) for all
  removed top-layer carbons (sampled uniformly when multiple vacancies exist)
- ``vacancy_cartesian_angstrom``: Cartesian position (Å) of the first removed atom
- ``vacancy_removed_original_index_zero_based`` /
  ``vacancies_removed_original_indices_zero_based``: removed atom index(es)
- ``vacancies_sublattice``: Bernal ``"alpha"`` / ``"beta"`` labels (``layers >= 2``)

Metal–carbon bonds use the default ``1.2`` connectivity factor (Pt–C ≈ 2.54 Å);
override per pair via ``{"Pt": 1.2, "C": 1.2, "Pt-C": 1.8}`` if needed.

Defect-biased placement
-----------------------

Unbiased lateral placement centers the cluster over a random top-layer slab
atom (``0.1 * cluster_radius`` jitter, or uniform fractional shift for a single
atom). When a slab records vacancies and ``defect_bias_probability > 0``, that
fraction of placements centers on a recorded vacancy with in-plane jitter
``max(0.1 * cluster_radius, 0.2)`` Å while keeping normal covalent adsorption
heights. Set ``defect_bias_probability=1.0`` to always target a vacancy or
``0.0`` for fully random placement.

.. _slab-as-target:

Using a slab as the GO target
-----------------------------

For ``system_type="surface"`` or ``"surface_adsorbate"``, the mobile top slab
layers are the search target—pass an empty composition ``[]``:

.. code-block:: python

   from scgo import run_go, make_defected_graphite_surface_config
   from scgo.param_presets import get_default_params

   results = run_go(
       [],
       params=get_default_params(),
       seed=42,
       surface_config=make_defected_graphite_surface_config(n_vacancies=1, seed=42),
       system_type="surface",
   )

On multimetallic slabs, slot 0 keeps the input chemical ordering while
remaining seeds diversify across random-permuted, surface-segregated, and
partially swapped orderings; GA enables ``anisotropic_rattle``,
``permutation``, and surface↔subsurface ``shell_swap`` (plus alloy slab +
adsorbate crossover on ``surface_adsorbate``).

``SurfaceSystemConfig`` options
-------------------------------

Build a custom slab with ASE or low-level builders in
:mod:`scgo.surface.presets` (``build_graphite_slab``,
``build_defected_graphite_slab``, ``build_n_doped_graphite_slab``,
``build_graphene_slab``, ``build_monovacancy_graphene_slab``) and wrap it in
:class:`~scgo.surface.config.SurfaceSystemConfig`:

.. list-table::
   :widths: 28 18 54
   :header-rows: 1

   * - Field
     - Default
     - Meaning
   * - ``slab``
     - Required
     - ASE ``Atoms`` slab (2D periodic)
   * - ``name``
     - ``"slab"``
     - Filesystem-safe ``path_key`` segment (presets set e.g. ``"graphite"``)
   * - ``adsorption_height_min`` / ``adsorption_height_max``
     - ``None`` / ``None``
     - Optional gap (Å) between slab top and lowest cluster atom. ``None``
       samples the full species-derived covalent window
       ``[0.7 * (r_i + r_j), connectivity_factor * (r_i + r_j)]``; explicit
       bounds are intersected with that window.
   * - ``surface_normal_axis``
     - ``2``
     - Normal axis index (``0`` = x, ``1`` = y, ``2`` = z)
   * - ``fix_all_slab_atoms``
     - ``True`` (presets: ``False``)
     - Freeze the entire slab
   * - ``n_relax_top_slab_layers`` / ``n_fix_bottom_slab_layers``
     - ``None`` / ``None``
     - Top layers to relax *or* bottom layers to freeze (specify at most one)
   * - ``layer_cluster_threshold_ang``
     - ``"auto"``
     - Vertical gap (Å) for grouping slab layers (``"auto"`` uses adaptive
       bimodal rumple-vs-interlayer gap detection)
   * - ``defect_bias_probability``
     - ``0.0`` (vacancy presets: ``0.5``)
     - Fraction of placements targeting a recorded slab vacancy (``0.0–1.0``)
   * - ``comparator_use_mic``
     - ``True``
     - Use minimum-image distances in GO uniqueness (:doc:`/uniqueness`)
   * - ``cluster_init_vacuum``
     - ``8.0``
     - Vacuum padding (Å) for initial gas-phase cluster construction before deposition
   * - ``init_mode``
     - ``"smart"``
     - Cluster init mode: ``smart``, ``seed+growth``, ``random_spherical``, or
       ``template`` (:doc:`/api/initialization`)
   * - ``max_placement_attempts``
     - ``200`` (presets: ``1000``)
     - Max steric placement retries per structure
   * - ``structure_connectivity_factor``
     - ``1.2``
     - Fallback bond-cutoff spec (float or element/pair dict) when GO/TS
       ``connectivity_factor`` is omitted
