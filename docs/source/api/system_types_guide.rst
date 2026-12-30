System Types Guide
==================

SCGO builds every workflow from three pieces: a **cluster** (also called the
**core** when molecules are present), an **adsorbate**, and a **slab**. Use this
guide to choose a system type and set the right surface, adsorbate, and
validation options. The full module reference lives at
:doc:`/api/system_types`.

Available system types
----------------------

Pass ``system_type`` as a run argument (not inside a preset dict, and not inside
``optimizer_params`` slots). SCGO supports six system types:

1. **gas_cluster**: cluster in vacuum (no slab, no adsorbates).
2. **surface_cluster**: cluster on a slab. Set ``surface_config``.
3. **gas_cluster_adsorbate**: cluster plus adsorbates in vacuum.
4. **surface_cluster_adsorbate**: cluster plus adsorbates on a slab. Set
   ``surface_config``.
5. **surface**: top layers of a bare slab as the search target. Set
   ``surface_config`` with ``fix_all_slab_atoms=False`` and a top/bottom layer
   policy.
6. **surface_adsorbate**: top slab layers plus adsorbate fragments (no cluster
   core). Set ``surface_config`` and ``adsorbates``.

Preset dicts returned by :func:`~scgo.param_presets.get_default_params` and
:func:`~scgo.param_presets.get_ts_search_params` are plain ``dict[str, Any]``
values (see :class:`~scgo.system_types.GLOptimizerParams` for the key layout).
For the policy objects themselves, see
:class:`~scgo.system_types.SystemPolicy` and
:class:`~scgo.system_types.AdsorbateDefinition` in the module reference.

Surface mobile connectivity
----------------------------

:func:`~scgo.system_types.validate_structure_for_system_type` checks supported
cluster deposits through
:func:`~scgo.surface.validation.validate_supported_cluster_deposit`. Two runtime
flags control mobile-region fragmentation (both default to ``False`` in GO
presets; TS presets default ``allow_cluster_fragmentation=True`` for
``surface_cluster``, ``surface``, and ``surface_adsorbate`` and ``False``
otherwise, while keeping ``allow_adsorbate_surface_detachment=False``):

- ``allow_cluster_fragmentation``: allow multiple disconnected core/mixed
  mobile subgroups.
- ``allow_adsorbate_surface_detachment``: allow adsorbate-only mobile subgroups
  on the slab without cluster contact (with exactly one core/mixed subgroup when
  fragmentation is off).

For ``*_adsorbate`` types, ``n_core_mobile`` is inferred from
``adsorbate_definition.core_symbols``.

Adsorbate subgraph integrity
----------------------------

When ``enforce_adsorbate_subgraph_integrity=True`` (default in GO/TS presets),
SCGO rejects disconnected adsorbate subgraphs.

- With runner-style ``adsorbates=Atoms | list[Atoms]`` input, each input fragment
  must be connected and SCGO stores fragment boundaries for per-fragment checks.
- For manual ``adsorbate_definition`` input, ``adsorbate_fragment_lengths`` is
  optional:

  - when provided, integrity is enforced per fragment;
  - when omitted, integrity is enforced on the full adsorbate block as one
    connected subgraph.

Adsorbate placement tuning
--------------------------

For ``*_adsorbate`` runs, ``connectivity_factor`` and
``cluster_adsorbate_config`` are accepted in both ``go_params`` and
``ts_params`` (``freeze_adsorbate_internal_geometry`` is a ``go_params`` knob):

- ``connectivity_factor``: bond cutoff (default ``1.2``, float or
  per-element/pair dict; see :doc:`/validation_and_constraints`).
- ``cluster_adsorbate_config``: optional
  :class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`. ``None``
  heights derive the covalent window. ``blmin_ratio`` stays at ``0.7``.
- ``freeze_adsorbate_internal_geometry``: keep fragments rigid after mutations
  (strict template mode). Default ``False`` still preserves intra-fragment bonds
  via tag-rigid GA operators.

Placement uses site-type-first selection with anti-repetition weights across
top (``vertex``), bridge (``edge``), and hollow (``facet``) candidates so
multi-coordinated hollow sites are sampled alongside on-top and bridge sites.
Planar surface discovery includes Voronoi-ridge long bridges on open facets
(such as ``fcc(110)``) and an unoccluded surface-atom fallback on stepped
surfaces (such as ``fcc(211)``). On multimetallic clusters and slabs,
candidates within each site type are inverse-frequency stratified by their
coordinating element environment so minority-element sites are sampled
alongside majority sites.

Mechanism targeting and rigid-core mode
---------------------------------------

Default ``gas_cluster_adsorbate`` and ``surface_cluster_adsorbate`` searches
(``go_target_mode="any"``, ``ts_target_mode="any"``,
``freeze_core_geometry=False``) explore and rank all elementary pathways by
general success heuristics. Advanced opt-in runs can separate adsorbate site
migration from metal-core isomerization (see :doc:`/parameters`):

- ``go_target_mode`` / ``ts_target_mode``: ``"adsorbate_repositioning"`` biases
  GA toward multi-site adsorbate sampling and restricts TS pairing and post-NEB
  Cartesian saddle-mode acceptance to adsorbate hops;
  ``"nanoparticle_restructuring"`` targets
  metal-core rearrangements while rejecting adsorbate-dominated saddles
  (basin hopping accepts ``"any"``, or ``"adsorbate_repositioning"`` when paired
  with ``freeze_core_geometry=True``).
- ``freeze_core_geometry`` and ``reference_core``: ``freeze_core_geometry=True``
  freezes the nanoparticle core via ``FixAtoms`` across GO and NEB (using
  ``reference_core`` when supplied, or a relaxed bare-core seed otherwise) and
  polishes flexible-core DB endpoints onto the frozen core frame when running
  standalone ``run_ts_search``.

Point-group symmetry
--------------------

``target_point_group``, ``symmetry_tol``, and ``symmetry_rmsd_max`` constrain
the nanoparticle core via libmolsymm (:doc:`/parameters`,
:doc:`/api/symmetry`). Analysis uses the core slice for every cluster-bearing
type. With a target, bare ``gas_cluster`` builds, moves, and relaxes in the
asymmetric unit. Soft cluster modes may break the group and tag
``point_group_broken``. Bare ``surface`` / ``surface_adsorbate`` ignore the
keys. Without a target, gas init still adds Wyckoff seeds for selected finite
groups (:doc:`/api/initialization`).

Defaults you rarely change
--------------------------

NEB path defaults come from each system type's
:class:`~scgo.system_types.SystemPolicy` and are consumed by
:func:`~scgo.param_presets.get_ts_search_params`:

- Surface types use minimum-image path interpolation
  (``neb_force_mic``).
- Endpoint alignment stays on by default
  (``neb_align_endpoints=True`` in TS presets).
- Surface types enable lattice-image remapping before NEB
  (``neb_surface_cell_remap``).
- Remap search span is set by ``neb_surface_max_lattice_shift`` in TS presets
  (default ``1`` cell in each in-plane direction).
- Surface bands apply path prep: moiety unwrap, discrete proper slab
  symmetries (a copy whose product energy drifts more than ``0.1`` eV is
  skipped), and diagnostic fidelity.
  See **Surface NEB** in :doc:`/parameters` and
  :mod:`scgo.ts_search.neb_surface`.

When a system has adsorbates, the GA partitions the mobile region with ASE tags
(core = ``0``, each fragment = ``1..N``):

- Crossover uses motif-preserving Deaven-Ho cut-and-splice
  (:class:`~scgo.ase_ga_patches.cutandsplicepairing.CutAndSplicePairing`, with
  built-in ``exploratory_probability`` / ``exploratory_minfrac`` fallback) using
  index-invariant alignment, exact rigid-half seam clearance, and ASE tags. For
  ``*_cluster_adsorbate`` types the core (tag ``0``) is cut per atom while each
  adsorbate fragment (tags ``1..N``) stays rigid and may inherit from either
  parent. For mono-metallic ``surface_adsorbate`` the mobile slab sheet
  (tag ``0``) stays on parent 0 while adsorbate fragments mix; for
  multimetallic ``surface_adsorbate`` both the alloy slab sheet
  (``split_core_tag=True``) and adsorbate fragments cross.
- Mutations keep intra-fragment geometry unchanged.
- Multimetallic compositions register core/slab-scoped ``permutation`` and
  ``shell_swap`` operators (``target_tags=[0]``, ``split_core_tag=True`` when
  adsorbates are present) with bounded saturating-entropy adaptive weights across
  all six system types—including ``*_adsorbate`` runs and surface↔subsurface
  segregation swaps on alloy slabs.
- Bare ``surface`` and ``surface_adsorbate`` runs include ``anisotropic_rattle``
  alongside ``rattle`` and ``in_plane_slide`` so in-plane sheet relaxation and
  out-of-plane buckling scale independently.
- Rotational, mirror, flattening, and breathing use core-only or adsorbate-scoped
  variants where noted; ``in_plane_slide`` and ``in_plane_rotate`` register
  whole-mobile variants on ``surface_cluster_adsorbate`` and adsorbate-scoped
  moves on ``surface_adsorbate`` (keeping the periodic slab sheet stationary).
  Untagged gas-phase clusters omit ``mirror``.
- ``fragment_reposition`` re-places one adsorbate on fresh surface sites (including
  ``surface_adsorbate`` slab-search runs).
- ``fragment_detach`` moves one intact, core-bound adsorbate onto a nearby slab
  site, and is registered only when ``allow_adsorbate_surface_detachment`` is
  true.

Operator clash checks use
:func:`~scgo.initialization.atomic_radii.build_blmin_from_zs`
(``BLMIN_RATIO_DEFAULT = 0.7``). Post-operator validation uses the shared
``connectivity_factor`` spec via
:func:`~scgo.system_types.validate_structure_for_system_type`.

Full module reference: :doc:`/api/system_types`.
