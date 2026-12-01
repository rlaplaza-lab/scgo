Point-group symmetry
====================

libmolsymm keeps a nanoparticle **core** inside a Schoenflies group.

Set ``target_point_group`` (plus ``symmetry_tol`` / ``symmetry_rmsd_max``) in
``go_params``. Initialization builds cores from Wyckoff plans (or
``SubgroupAssembly``). Bare ``gas_cluster`` keeps exact enforcement through
moves and local relaxation. Soft cluster modes may break the group after
placement and record ``point_group_broken``. Bare ``surface`` /
``surface_adsorbate`` ignore these keys.

Without a target, gas init still seeds selected finite groups via Wyckoff
templates (see :doc:`/api/initialization`). User knobs:
:doc:`/parameters`. System-type behavior:
:doc:`/api/system_types_guide`.

Policy
------

.. autofunction:: scgo.symmetry.policy.normalize_point_group
.. autofunction:: scgo.symmetry.policy.contains_required_point_group
.. autofunction:: scgo.symmetry.policy.enforce_exact_symmetry
.. autofunction:: scgo.symmetry.policy.point_group_applies

Analysis and validation
-----------------------

.. autoclass:: scgo.symmetry.analyze.ClusterSymmetry
   :members:
   :undoc-members:

.. autofunction:: scgo.symmetry.analyze.analyze_cluster_symmetry
.. autofunction:: scgo.symmetry.validate.apply_point_group_validation

Assembly and operators
----------------------

.. autofunction:: scgo.symmetry.assembly.build_symmetric_cluster
.. autofunction:: scgo.symmetry.assembly.build_wyckoff_cluster
.. autofunction:: scgo.symmetry.policy.iter_finite_point_groups

.. autoclass:: scgo.symmetry.operators.DualSymmetricPairing
   :members:
   :undoc-members:
   :exclude-members: _*

.. autoclass:: scgo.symmetry.operators.FragmentThenStructuralPairing
   :members:
   :undoc-members:
   :exclude-members: _*

.. autoclass:: scgo.symmetry.operators.SymmetricCorePairing
   :members:
   :undoc-members:
   :exclude-members: _*

.. autoclass:: scgo.symmetry.operators.SymmetricCoreMutation
   :members:
   :undoc-members:
   :exclude-members: _*

.. autoclass:: scgo.symmetry.constraints.PointGroupProjection
   :members:
   :undoc-members:
   :exclude-members: _*
