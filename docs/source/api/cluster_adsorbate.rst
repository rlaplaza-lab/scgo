Cluster adsorbate placement
===========================

Hierarchical core + rigid fragment initialization and GA repositioning.
Configuration (:class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`),
convex-hull / planar-layer surface site discovery
(:mod:`scgo.cluster_adsorbate.sites`), single-fragment placement
(:mod:`scgo.cluster_adsorbate.placement`), and structural checks
(:mod:`scgo.cluster_adsorbate.validation`) are documented under
*Submodule reference* below.

Hierarchical builds
-------------------

.. autofunction:: scgo.cluster_adsorbate.hierarchical.build_hierarchical_core_fragment_cluster
.. autofunction:: scgo.cluster_adsorbate.hierarchical.build_hierarchical_core_fragment_cluster_batch
.. autofunction:: scgo.cluster_adsorbate.hierarchical.build_adsorbate_only_cluster

Pre-GO feasibility checks
-------------------------

.. autofunction:: scgo.cluster_adsorbate.feasibility.validate_adsorbate_placement_feasibility
.. autofunction:: scgo.cluster_adsorbate.feasibility.estimate_fragment_footprint_radius

GA repositioning and rigid geometry
-----------------------------------

.. autoclass:: scgo.cluster_adsorbate.reposition.FragmentRepositionMutation
   :members:

.. autoclass:: scgo.cluster_adsorbate.detach.FragmentDetachMutation
   :members:

.. autofunction:: scgo.cluster_adsorbate.rigid.enforce_frozen_adsorbate_geometry
.. autofunction:: scgo.cluster_adsorbate.rigid.restore_rigid_adsorbate_fragments

Radii and steric scoring
------------------------

Operator clash checks use covalent-radius ``blmin`` tables
(``BLMIN_RATIO_DEFAULT = 0.7``). Structure validation uses that floor and the
``connectivity_factor`` bond cutoff (default ``1.2``) via
:func:`~scgo.system_types.validate_structure_for_system_type`.
``height_min`` and ``height_max`` default to ``None``.

.. autofunction:: scgo.initialization.atomic_radii.build_blmin
.. autofunction:: scgo.initialization.atomic_radii.build_blmin_from_zs
.. autofunction:: scgo.initialization.steric_scoring.steric_deficit
.. autofunction:: scgo.initialization.steric_scoring.steric_deficit_two_sets

Submodule reference
-------------------

.. automodule:: scgo.cluster_adsorbate.config
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.cluster_adsorbate.placement
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.cluster_adsorbate.validation
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.cluster_adsorbate.sites
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.cluster_adsorbate.constraints.attach_adsorbate_internal_geometry_constraints
.. autofunction:: scgo.cluster_adsorbate.constraints.attach_core_fixatoms
.. autofunction:: scgo.cluster_adsorbate.constraints.resolve_reference_core_atoms
.. autofunction:: scgo.cluster_adsorbate.constraints.prepare_atoms_for_local_relax
.. autofunction:: scgo.cluster_adsorbate.relax.relax_metal_cluster_with_adsorbate
