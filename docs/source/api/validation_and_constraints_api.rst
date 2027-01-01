Validation and constraints API
==============================

Surface validation, slab constraints, minima search orchestration, and core GA
operators referenced by :doc:`/validation_and_constraints`. Transition-state
and NEB API modules live in :doc:`/api/ts_search`; initialization constants
live in :doc:`/api/initialization`; adsorbate validation and rigid-bond
constraints live in :doc:`/api/cluster_adsorbate`.

Surface validation and slab constraints
---------------------------------------

.. automodule:: scgo.surface.validation
   :members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.surface.constraints
   :members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.initialization.geometry_helpers
   :members:
   :show-inheritance:
   :no-index:

Minima search and GA operators
------------------------------

.. automodule:: scgo.minima_search.core
   :members:
   :show-inheritance:
   :exclude-members: _*

.. autoclass:: scgo.algorithms.start_generators.SurfaceSlabStartGenerator
   :members:
   :show-inheritance:

.. autoclass:: scgo.ase_ga_patches.cutandsplicepairing.CutAndSplicePairing
   :members:
   :show-inheritance:
