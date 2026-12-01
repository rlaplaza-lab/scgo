Point-group symmetry
====================

libmolsymm-backed helpers that keep a nanoparticle **core** inside a target
Schoenflies group. See :doc:`/parameters` (``target_point_group``) for the
user-facing search knobs.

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
