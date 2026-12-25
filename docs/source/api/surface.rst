Surface workflows
=================

Slab configuration, deposition, and validation for supported-cluster runs.

For end-to-end recipes on building graphene and graphite slabs (pristine,
vacancy-defected, or N-doped) and using them for cluster global optimization,
see :doc:`/surface_slab_guide`.

Deposition and adsorbate initialization
---------------------------------------

:func:`~scgo.surface.deposition.create_deposited_cluster` builds initial
structures for ``surface_cluster`` and ``surface_cluster_adsorbate``:

- **Plain cluster**: gas-phase seed via :mod:`scgo.initialization` (``init_mode``
  on :class:`~scgo.surface.config.SurfaceSystemConfig`), then rotate/translate
  above the slab. Height is the covalent window of the lowest cluster atom,
  intersected with any adsorption-height override.
- **Cluster + adsorbate**: hierarchical core + fragment placement (hull sites,
  ranked steric candidates), then deposit with surface-biased rotation.
- **Adsorbate-only mobile region** (empty ``core_symbols``): fragments placed
  directly on slab top-layer hull sites via
  :func:`~scgo.cluster_adsorbate.placement.place_fragment_on_cluster`.

For ``surface`` / ``surface_adsorbate``, GA/BH search the top slab layers
(see :mod:`scgo.surface.partition`). Bare ``surface`` seeds rattle top-layer
atoms (and diversify chemical orderings across mobile lattice sites on
multimetallic slabs via :class:`~scgo.algorithms.start_generators.SurfaceSlabStartGenerator`);
``surface_adsorbate`` deposits adsorbate fragments onto the slab and searches
top layers plus adsorbates. Planar metal and graphite/graphene top layers use
:func:`~scgo.cluster_adsorbate.sites.planar_layer_site_candidates` (including
Voronoi-ridge long bridges on open facets such as ``fcc(110)`` and an
unoccluded-atom fallback in :func:`~scgo.surface.deposition.slab_surface_layer`
on stepped surfaces such as ``fcc(211)``).

.. autoclass:: scgo.surface.config.SurfaceSystemConfig
   :members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.surface.make_surface_config
.. autofunction:: scgo.surface.describe_surface_config
.. autofunction:: scgo.surface.adsorption_energy

Slab search partitioning
------------------------

.. automodule:: scgo.surface.partition
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.cluster_adsorbate.sites.planar_layer_site_candidates
   :no-index:

Deposition
----------

.. automodule:: scgo.surface.deposition
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

Presets
-------

.. automodule:: scgo.surface.presets
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

Composition builders for campaigns live in :mod:`scgo.runner_api`
(``build_one_element_compositions``, ``build_two_element_compositions``);
high-level runners are in :doc:`/api/runner_api`.
