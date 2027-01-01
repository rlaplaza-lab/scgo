Validation and constraints
==========================

SCGO enforces two coupled contracts during global optimization:

- **Constraints** define which atoms or internal distances cannot move
  (slab fixation, core freezing, adsorbate rigidity).
- **Validation** rejects illegal structures (clashes, broken connectivity,
  slab penetration, disallowed fragmentation or detachment).

Transition-state pair selection, NEB pre-screen gates, and saddle Hessian
verification are documented in :doc:`/ts_and_neb`.

Connectivity and steric cutoffs
-------------------------------

Interatomic thresholds scale the ASE Cordero covalent-radius sum
``scale * (r_i + r_j)``:

.. list-table::
   :widths: 34 12 54
   :header-rows: 1

   * - Constant / knob
     - Default
     - Role
   * - ``CONNECTIVITY_FACTOR`` / ``connectivity_factor``
     - ``1.2``
     - Bonded when ``d <= threshold``. Accepts a float, per-element dict
       (missing elements use ``1.2``), or pair override such as
       ``{"Pt": 1.2, "C": 1.2, "Pt-C": 1.8}``. Precedence: explicit
       ``connectivity_factor`` → ``ClusterAdsorbateConfig`` →
       ``SurfaceSystemConfig`` → ``1.2``.
   * - ``BOND_LENGTH_SCALE``
     - ``1.0``
     - Target nearest-neighbor bond length for placement and templates.
   * - ``BLMIN_RATIO_DEFAULT`` / ``blmin_ratio``
     - ``0.7``
     - Steric clash floor (``d < threshold``) for growth, seeds, GA offspring,
       deposition, adsorbate placement, and stored minima.
   * - ``CLASH_HARD_CAP_FACTOR``
     - ``0.4``
     - Absolute hard cap used by geometric prefilters and NEB prescreens
       (:func:`~scgo.system_types.connectivity_factor.effective_clash_factor`
       never drops below ``0.4``).

What counts as legal
--------------------

- **Gas systems** (``gas_cluster``, ``gas_cluster_adsorbate``): must form a
  single connected component with no clashes.
- **Supported clusters** (``surface_cluster``, ``surface_cluster_adsorbate``):
  checked by :func:`~scgo.system_types.validate_structure_for_system_type` and
  :func:`~scgo.surface.validation.validate_supported_cluster_deposit` for
  clashes, connectivity, slab contact (within the top-layer window
  ``SURFACE_LAYER_THICKNESS_SCALE = 2.0`` times largest slab covalent radius),
  and penetration (tolerance ``0.1`` Å below nominal slab top).
- **Bare** ``surface``: checks slab-prefix layout via
  :func:`~scgo.surface.partition.validate_slab_search_config` and MIC clashes
  (even if all slab atoms are fixed). On mobile-top-layer slabs,
  ``n_slab_deposit`` is automatically inferred as ``part.n_fixed`` so detached
  or migrated sheets are rejected.
- ``surface_adsorbate`` (mobile top layers): validated in **two physical
  stages**—mobile slab layers against the frozen prefix (Alvarez vdW stacking
  on layered crystals, covalent on metals), then adsorbates against the full
  slab including the relaxed top layer. Pass ``composition=[]`` (metal cores
  are rejected up front).

Outcome toggles
---------------

Internally these flags travel as
:class:`~scgo.system_types.StructureValidationPolicy`:

.. list-table::
   :widths: 36 10 26 28
   :header-rows: 1

   * - Toggle
     - Default
     - Gas (``gas_cluster_adsorbate``)
     - Surface (``surface_cluster_adsorbate``)
   * - ``allow_cluster_fragmentation``
     - ``False``
     - Ignored (no slab)
     - Multiple core/mixed subgroups allowed; each must touch slab
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - Ignored
     - Adsorbate-only subgroups on slab allowed; registers GA ``fragment_detach``
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Each fragment must stay connected
     - Each fragment must stay connected
   * - ``freeze_adsorbate_internal_geometry``
     - ``False``
     - Rigid fragment (``FixBondLengths``)
     - Rigid fragment (``FixBondLengths``)
   * - ``validate_combined_structure`` (``ClusterAdsorbateConfig``)
     - ``True``
     - Pre/post-relax combined check
     - Pre/post-relax combined check

When validation runs
--------------------

Every candidate passes through
:func:`~scgo.system_types.validate_minimum_structure`:

- **Basin hopping:** validates each relaxed trial (an invalid initial seed logs
  a warning; later moves and the final gate reject invalid minima).
- **Genetic algorithm:** validates children before relaxation and before DB
  storage.
- ``simple_go``: validates its single relaxed structure and returns ``[]``
  if invalid.
- **Post-GO:** :func:`~scgo.minima_search.core.run_trials` structurally gates
  all candidates before deduplication (:doc:`/uniqueness`) and optional Hessian
  validation.

Constraint model
----------------

Slab fixation
~~~~~~~~~~~~~

Configured on :class:`~scgo.surface.config.SurfaceSystemConfig` via
``fix_all_slab_atoms=True`` (default), ``n_relax_top_slab_layers=N``, or
``n_fix_bottom_slab_layers=L-N`` and attached by
:func:`~scgo.surface.constraints.attach_slab_constraints_from_surface_config`.
Layer membership is clustered from the unrelaxed reference ``config.slab`` so
buckled top-layer atoms stay mobile. Refreshing slab fixation preserves
existing non-``FixAtoms`` constraints (such as adsorbate ``FixBondLengths``).

Core freeze
~~~~~~~~~~~

On ``gas_cluster_adsorbate`` and ``surface_cluster_adsorbate``, setting
``freeze_core_geometry=True`` (optionally with ``reference_core``) pins
``[fixed_slab | core]`` via ``FixAtoms``
(:func:`~scgo.cluster_adsorbate.constraints.attach_core_fixatoms`) across GO
init, adsorbate-only moves, and NEB (:doc:`/ts_and_neb`). On TorchSim runs,
ASE ``FixAtoms`` maps directly to ``torch_sim.constraints.FixAtoms``. For
standalone gas-phase relaxations, pass ``fix_core=True`` to
:func:`~scgo.cluster_adsorbate.relax.relax_metal_cluster_with_adsorbate`.

Adsorbate rigidity
~~~~~~~~~~~~~~~~~~

``freeze_adsorbate_internal_geometry=True`` triggers
:func:`~scgo.cluster_adsorbate.constraints.attach_adsorbate_internal_geometry_constraints`,
attaching **one** combined ``FixBondLengths`` across all adsorbate fragments
(preserving ``FixAtoms``). Per fragment, it chooses a full-row-rank greedy
shortest-first distance basis (``3n - 6`` for 3D, ``2n - 3`` for planar
``n >= 4``, ``n - 1`` for linear ``n >= 3``) so SHAKE avoids singular or
redundant constraints (note: collinear bending and planar out-of-plane modes
have zero first-order distance gradient). On TorchSim GPU relaxations and NEB,
this maps to
:class:`~scgo.calculators.torchsim_constraints.TorchSimFixBondLengths`
(iterative Newton-PCG SHAKE + RATTLE force projection, honoring ``FixAtoms``
endpoints with ``inv_mass = 0``).

MIC semantics
-------------

Gas types always use ``use_mic=False``. Surface types derive GO MIC from
``SurfaceSystemConfig.comparator_use_mic`` via
:func:`~scgo.system_types.resolve_structure_mic` (raising if ``surface_config``
is ``None``). Transition-state workflows always force MIC on surface types
(:doc:`/uniqueness`, :doc:`/ts_and_neb`).
