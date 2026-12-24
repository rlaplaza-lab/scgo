Point-group symmetry
====================

libmolsymm keeps a nanoparticle **core** inside a Schoenflies group.

Set ``target_point_group`` (plus ``symmetry_tol`` / ``symmetry_rmsd_max``) in
``go_params``. Initialization combines Wyckoff assembly with symmetry-aware
prior-seed reuse and PG-filtered templates: exact-composition seeds keep
supergroup/exact matches as-is, snap near-symmetric structures within
``symmetry_rmsd_max``, and discard incompatible geometries; sub-composition
seeds grow in ``target_point_group`` Wyckoff orbits around aligned cores or
rescue small low-symmetry motifs (including ``C1`` seeds and relaxed dimers)
via Wyckoff coset replication and aligned heterogeneous combination. Bare
``gas_cluster`` keeps exact enforcement through moves and local relaxation.
Soft cluster modes may break the group after placement and record
``point_group_broken``. Bare ``surface`` / ``surface_adsorbate`` ignore these
keys.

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

When a target point group is not detected at strict ``tol`` and ``rmsd_max``
(``symmetry_rmsd_max``) is provided,
:func:`~scgo.symmetry.representatives.symmetrize_cluster_core` retries
``molsymm.analyze`` across escalating loosened primary tolerances before
projecting, then checks ``rms <= rmsd_max`` and verifies post-projection
containment back at strict ``tol``.

.. autoclass:: scgo.symmetry.analyze.ClusterSymmetry
   :members:
   :undoc-members:

.. autofunction:: scgo.symmetry.analyze.analyze_cluster_symmetry
.. autofunction:: scgo.symmetry.validate.apply_point_group_validation
.. autofunction:: scgo.symmetry.representatives.symmetrize_cluster_core

Assembly and operators
----------------------

.. autofunction:: scgo.symmetry.assembly.build_symmetric_cluster
.. autofunction:: scgo.symmetry.assembly.build_wyckoff_cluster
.. autofunction:: scgo.symmetry.policy.iter_finite_point_groups

.. autoclass:: scgo.symmetry.seed_symmetry.SymmetricSeedRole
   :members:
   :undoc-members:

.. autoclass:: scgo.symmetry.seed_symmetry.ScreenedSeedCandidate
   :members:
   :undoc-members:

.. autofunction:: scgo.symmetry.seed_symmetry.rescue_exact_seed_for_point_group
.. autofunction:: scgo.symmetry.seed_symmetry.screen_sub_candidates_for_point_group
.. autofunction:: scgo.symmetry.seed_symmetry.assemble_symmetric_seeds
.. autofunction:: scgo.symmetry.seed_symmetry.combine_seeds_symmetric
.. autofunction:: scgo.symmetry.seed_symmetry.grow_or_combine_seeds_symmetric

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

.. autofunction:: scgo.symmetry.constraints.attach_point_group_constraint
.. autofunction:: scgo.symmetry.constraints.strip_point_group_constraints

.. note::

   :meth:`~scgo.symmetry.constraints.PointGroupProjection.todict` raises
   :class:`NotImplementedError` because ASE databases cannot deserialize the
   live ``molsymm``-backed projection constraint. Call
   :func:`~scgo.symmetry.constraints.strip_point_group_constraints` after local
   relaxation and before serializing structures to an ASE database or trajectory.
