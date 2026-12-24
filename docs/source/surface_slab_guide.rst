Surface slabs for global optimization
======================================

This guide shows how to build graphene and graphite slabs and use them as
substrates for cluster global optimization, both pristine and with defects
(vacancies, dopants). It complements the API reference in :doc:`/api/surface`
and the recipes in :doc:`/quickstart`.

SCGO supports two slab roles for ``surface_cluster`` /
``surface_cluster_adsorbate`` (deposit and optimize a nanoparticle on top) and
for ``surface`` / ``surface_adsorbate`` (let the search move the top slab
layers, with or without an adsorbate fragment, and leave the lower layers
fixed).

.. note::

   All slabs use slab-style periodic boundary conditions: periodic in the two
   in-plane directions and open along the vacuum (surface-normal) axis. For the
   default orientation the surface normal is ``z`` (``pbc=(True, True, False)``).
   :class:`~scgo.surface.config.SurfaceSystemConfig` normalizes any slab you
   pass and raises if no periodic dimension is present.

Choosing a substrate
--------------------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Slab
     - Use when
   * - Graphite (pristine)
     - Multi-layer support; the deposited cluster sits on the top graphene
       sheet. Built with :func:`~scgo.make_graphite_surface_config`
       (default: HOPG 5×5 × 3 layers) or
       :func:`~scgo.make_hopg_5x5_graphite_surface_config`.
   * - Graphene (pristine, monolayer)
     - Single free-standing sheet. Built with
       :func:`~scgo.make_graphene_surface_config`.
   * - Defected graphite
     - Graphite with one or more top-layer carbon vacancies. Built with
       :func:`~scgo.make_defected_graphite_surface_config` or
       :func:`~scgo.make_hopg_5x5_defected_graphite_surface_config`.
   * - Monovacancy graphene
     - Single-layer graphene with one removed carbon atom; placement can target
       the vacancy. Built with :func:`~scgo.make_graphene_surface_config`
       (``monovacancy=True``).
   * - N-doped graphite
     - Graphite with top-layer carbons substituted by nitrogen. Built with
       :func:`~scgo.make_n_doped_graphite_surface_config`.

Pristine slabs (no defects)
---------------------------

The presets build the slab, configure deposition heights, and return a ready
:class:`~scgo.surface.config.SurfaceSystemConfig`.

.. code-block:: python

   from scgo import run_go, make_graphite_surface_config, make_graphene_surface_config
   from scgo.param_presets import get_default_params

   # Graphite: default is HOPG 5x5 x 3 layers (150 C, 30 Angstrom vacuum)
   graphite_cfg = make_graphite_surface_config()

   # Smaller graphene monolayer: 4x4 repetition, 18 Angstrom cell height
   graphene_cfg = make_graphene_surface_config(nx=4, ny=4, cell_height=18.0)

   results = run_go(
       "Pt5",
       params=get_default_params(),
       seed=42,
       surface_config=graphite_cfg,
       system_type="surface_cluster",
   )

Both configs set ``fix_all_slab_atoms=False`` with ``n_relax_top_slab_layers=1``
so the surface layer can relax with the deposited cluster. Raise the layer count
or pass ``fix_all_slab_atoms=True`` to freeze the whole slab. Graphite presets
stack odd layers with Bernal AB primitive-cell shift ``(2 * a1 + a2) / 3`` at
``3.35`` Å interlayer spacing and shift the stack by ``vacuum / 2`` along ``z``
inside ``cell_z = (layers - 1) * 3.35 + vacuum`` so equal vacuum clearance sits
above and below the slab.

Metal–carbon contacts use the same ``1.2`` cutoff (Pt–C is about 2.54 Å).
A longer contact is a pair override, for example
``{"Pt": 1.2, "C": 1.2, "Pt-C": 1.8}``.

Defective slabs
---------------

Defects are recorded on the returned ``Atoms`` so the deposition pipeline can
see them. Defect builders populate ``slab.info`` (on top
of the Bernal AB ``(2 * a1 + a2) / 3`` primitive-cell stacking and exact
``vacuum / 2`` ``z``-centering used by all graphite builders):

* ``vacancies_cartesian_angstrom``: list of Cartesian positions (3-vectors, Å)
  for every removed top-layer atom on defected graphite slabs
  (:func:`~scgo.surface.presets.build_defected_graphite_slab` and
  :func:`~scgo.surface.presets.build_hopg_5x5_defected_graphite_slab`). When
  multiple vacancies are present, defect-biased placement samples uniformly
  across this list.
* ``vacancy_cartesian_angstrom``: the Cartesian position (3-vector, Å) of the
  removed atom (the first removed atom in index order for multi-vacancy
  graphite), used directly for single-vacancy slabs.
* ``vacancy_removed_original_index_zero_based`` and
  ``vacancies_removed_original_indices_zero_based``: zero-based indices of the
  first and all removed atoms in the pristine slab.
* ``vacancies_sublattice``: list of ``"alpha"`` (atop a lower-layer carbon) or
  ``"beta"`` (above a lower-layer hexagon center) Bernal sublattice labels for
  each removed top-layer atom when ``layers >= 2``.

Graphite with vacancies
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from scgo import make_defected_graphite_surface_config

   cfg = make_defected_graphite_surface_config(
       n_vacancies=1, seed=42
   )
   assert "vacancy_cartesian_angstrom" in cfg.slab.info

The vacancies are removed from the **top layer** of the graphite stack. The
preset defaults ``defect_bias_probability=0.5`` (same as graphene monovacancy)
so cluster-on-slab searches bias a fraction of placements onto the vacancy;
pass ``defect_bias_probability=0.0`` for fully random placement. To use the
same slab directly as the GO target (no nanoparticle core), pass an empty
composition and ``system_type="surface"``. See :ref:`slab-as-target`.

Graphene monovacancy
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from scgo import make_graphene_surface_config

   # Default defect_bias_probability=0.5 and name="graphene_monovacancy"
   cfg = make_graphene_surface_config(nx=4, ny=4, monovacancy=True)

   # Optional reconstruction seed: displace two nearest vacancy neighbours
   cfg = make_graphene_surface_config(
       nx=4, ny=4, monovacancy=True, reconstruct=True, reconstruction_shift=0.10
   )

The removed atom is the one closest to the cell center (see
:func:`~scgo.surface.presets.build_monovacancy_graphene_slab`). With
``reconstruct=True`` the two closest vacancy neighbours are shifted along their
bond axes, seeding the usual reconstruction around the vacancy.

N-doped graphite
~~~~~~~~~~~~~~~~

.. code-block:: python

   from scgo import make_n_doped_graphite_surface_config

   cfg = make_n_doped_graphite_surface_config(
       n_dopants=2, seed=42
   )

Defect-biased nanoparticle placement
------------------------------------

By default, non-biased lateral placement centers the deposited cluster on a
random **top-layer** slab atom (with ``0.1 * cluster_radius`` in-plane jitter,
or a uniform fractional cell shift for a single atom). When a slab carries
``vacancies_cartesian_angstrom`` or ``vacancy_cartesian_angstrom`` and you set
``defect_bias_probability > 0`` on the config, that fraction of placements
centers on a recorded vacancy (sampled uniformly when multiple vacancies exist)
with in-plane jitter ``max(0.1 * cluster_radius, 0.2)`` Å (enforcing a ``0.2`` Å
minimum lateral jitter even for single-atom deposits), while the rest stay
random. That keeps defect coverage without losing diversity.

.. code-block:: python

   from scgo import make_defected_graphite_surface_config, make_graphene_surface_config

   # Land on the vacancy every time
   cfg = make_graphene_surface_config(
       nx=4, ny=4, monovacancy=True, defect_bias_probability=1.0
   )

   # Mix of defect-targeted and random placements (default for monovacancy
   # graphene and for make_defected_graphite_surface_config)
   cfg = make_graphene_surface_config(nx=4, ny=4, monovacancy=True)  # 0.5

   cfg = make_defected_graphite_surface_config(
       n_vacancies=1, seed=42
   )  # defect_bias_probability=0.5 by default

The bias only changes the in-plane center of the cluster. The height above the
slab still follows the normal adsorption-height range, so the cluster stays in
bonding range of the vacancy's neighbours. Setting
``defect_bias_probability=0.0`` (the default for pristine slabs) leaves
placement fully random.

.. _slab-as-target:

Using a slab as the GO target
-----------------------------

For ``surface`` / ``surface_adsorbate`` the top slab layers (not a deposited
core) are the search variables. Pass an empty composition and set the slab to
relax its surface region:

.. code-block:: python

   from scgo import run_go, make_defected_graphite_surface_config
   from scgo.param_presets import get_default_params

   surface_config = make_defected_graphite_surface_config(
       n_vacancies=1, seed=42
   )

   results = run_go(
       [],                       # no nanoparticle core
       params=get_default_params(),
       seed=42,
       surface_config=surface_config,
       system_type="surface",
   )

Add an adsorbate (for example ``OH``) and switch to ``surface_adsorbate`` to
optimize the top layers plus the fragment. On multimetallic slabs, initial
candidates keep slot 0 at the input chemical ordering and diversify remaining
slots across random-permuted, surface-segregated, and partially swapped alloy
orderings; GA runs also enable ``permutation`` and surface↔subsurface
``shell_swap`` mutations (plus alloy slab + adsorbate crossover on
``surface_adsorbate``). See :doc:`/quickstart` for the full adsorbate recipe.

Tuning deposition
-----------------

Key options on :class:`~scgo.surface.config.SurfaceSystemConfig`:

* ``adsorption_height_min`` / ``adsorption_height_max``: optional gap between
  the slab top and the lowest cluster atom. Both :class:`~scgo.surface.config.SurfaceSystemConfig`,
  :func:`~scgo.surface.make_surface_config`, and all graphite and graphene
  presets default both to ``None``, which samples the species-derived covalent
  window from ``0.7 * (r_i + r_j)`` to ``connectivity_factor * (r_i + r_j)``.
  Any explicit band is intersected with that covalent window, and accepted
  placements must also pass the ``0.7`` steric clash check.
* ``max_placement_attempts``: retries per structure (default ``200`` on
  ``SurfaceSystemConfig`` / ``make_surface_config``; ``1000`` on the graphite
  and graphene presets) before giving up on a sterically valid placement.
* ``defect_bias_probability``: fraction of placements targeting the vacancy
  (0.0-1.0; ignored when the slab has no recorded vacancy).
* ``fix_all_slab_atoms`` / ``n_relax_top_slab_layers``: how much of the slab
  relaxes during local optimization.

Low-level builders
------------------

For full control, build the ``Atoms`` directly and wrap them in a config:

.. code-block:: python

   from ase import Atoms
   from scgo.surface import SurfaceSystemConfig, build_graphene_slab
   from scgo.surface.presets import build_monovacancy_graphene_slab

   graphene_sheet = build_graphene_slab(nx=6, ny=6, a=2.46, cell_height=18.0)
   defected = build_monovacancy_graphene_slab(nx=6, ny=6, reconstruct=True)

   cfg = SurfaceSystemConfig(
       slab=defected,
       fix_all_slab_atoms=False,
       n_relax_top_slab_layers=1,
       defect_bias_probability=0.5,
   )

Available builders in :mod:`scgo.surface.presets`:
``build_graphite_slab``, ``build_hopg_5x5_graphite_slab``,
``build_defected_graphite_slab``, ``build_hopg_5x5_defected_graphite_slab``,
``build_n_doped_graphite_slab``, ``build_graphene_slab``,
``build_monovacancy_graphene_slab``. The config wrappers
(``make_*_surface_config``, including the HOPG 5×5 helpers) are the
recommended entry point for GO runs.
