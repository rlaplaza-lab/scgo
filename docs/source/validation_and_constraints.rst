Validation and Constraints
==========================

SCGO checks two related things: which atoms may move (constraints), and which
structures are legal (validation). Outcome toggles control how strict the
surface search is when a structure splits or detaches.

What constraints and validation do
----------------------------------

- **Constraints** define what atoms may move: slab fixation, core freezing, and
  adsorbate rigidity.
- **Validation** rejects structures that violate the allowed geometry: clashes,
  connectivity, penetration, and fragmentation rules.
- **Outcome toggles** decide how permissive the surface search can be when a
  structure is partially detached or fragmented.

A relaxed structure is only legal relative to the constraints that defined the
search. Read them together.

What counts as connected
------------------------

Gas systems (``gas_cluster`` and ``gas_cluster_adsorbate``) must form a single
connected component. A fragmented bare cluster or a gas adsorbate detached from
its core is rejected.

Surface systems (``surface_cluster`` and the ``*_adsorbate`` variants) require
connectivity and slab contact for each mobile subgroup, through
:func:`~scgo.system_types.validate_structure_for_system_type` and
:func:`~scgo.surface.validation.validate_supported_cluster_deposit`.

The bare ``surface`` type checks the slab-prefix layout through
:func:`~scgo.surface.partition.validate_slab_search_config` and always enforces
MIC steric clash checks (``BLMIN_RATIO_DEFAULT = 0.7``), even when all slab
atoms are fixed. On mobile-top-layer prefix slabs,
:func:`~scgo.system_types.validate_structure_for_system_type` automatically
infers ``n_slab_deposit = part.n_fixed`` (even when callers pass
``n_slab_deposit=None``) so the mobile top layer(s) are checked against the
frozen bottom prefix via
:func:`~scgo.surface.validation.validate_supported_cluster_deposit`.

All global optimizers use the same validation rule set when a ``system_type`` is
supplied. Placement uses looser steric floors than the final check, so the
search can explore broadly while illegal candidates are still dropped before the
final set.

Internally those outcome flags travel as one
:class:`~scgo.system_types.StructureValidationPolicy`. Public ``go_params`` /
runner kwargs are unchanged.

Outcome toggles
---------------

Defaults come from :doc:`/parameters` and
:class:`~scgo.system_types.GLOptimizerParams`.

.. list-table::
   :widths: 38 10 30 32
   :header-rows: 1

   * - Toggle
     - Default
     - Gas (``gas_cluster_adsorbate``)
     - Surface (``surface_cluster_adsorbate``)
   * - ``allow_cluster_fragmentation``
     - ``False``
     - n/a (no slab)
     - Multiple core/mixed subgroups OK, each must touch slab
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - n/a
     - Adsorbate-only subgroups on slab allowed
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Fragments kept connected
     - Fragments kept connected
   * - ``freeze_adsorbate_internal_geometry``
     - ``False``
     - Rigid fragment (``FixBondLengths``)
     - Rigid fragment (``FixBondLengths``)
   * - ``validate_combined_structure`` (``ClusterAdsorbateConfig``)
     - ``True``
     - Pre/post-relax combined check
     - Pre/post-relax combined check

.. note::

   ``allow_cluster_fragmentation`` and ``allow_adsorbate_surface_detachment`` are
   surface-only. Gas paths ignore them because there is no slab. Surface
   defaults require a single connected mobile component touching the slab.
   When ``allow_adsorbate_surface_detachment`` is true, the genetic algorithm
   also registers ``fragment_detach``, which moves one intact fragment from the
   cluster onto a nearby slab site; that operator is absent when the flag is false.

How validation runs during global optimization
----------------------------------------------

Every candidate minimum goes through
:func:`~scgo.system_types.validate_minimum_structure` (a thin wrapper over
:func:`~scgo.system_types.validate_structure_for_system_type`):

- Basin Hopping validates each relaxed trial. The initial seed is checked
  softly: a failure is logged as a warning and the run continues (later moves
  and the final gate still reject disconnected minima).
- The genetic algorithm validates each child before relaxation and uses the same
  helper for storage.
- ``simple_go`` validates its single relaxed structure when a ``system_type`` is
  given and returns an empty list if it is invalid.

After global optimization,
:func:`~scgo.minima_search.core.run_trials` structurally gates candidates before
deduplication and the Hessian/vibration check. See :doc:`/uniqueness`. Surface
candidates are checked against the prepared slab
search config when the slab is the search target, and the frozen bottom-layer
prefix is used as the deposit boundary (``n_slab_deposit``) — automatically
inferred as ``part.n_fixed`` on mobile-top-layer prefix slabs even when callers
pass ``n_slab_deposit=None`` — so a detached / migrated search-mobile sheet is
rejected at every gate (GA, basin hopping, and post-GO).

For ``surface_adsorbate`` with mobile top slab layers, validation runs in **two
physical stages**: first checking the mobile top slab layer(s) against the
frozen slab prefix (interlayer vdW stacking on layered crystals, covalent on
metals), and then checking the adsorbate fragment(s) against the full slab
including the relaxed top layer (penetration relative to the actual top layer,
fragment integrity, and species-aware Alvarez vdW stacking or covalent
adsorbate–surface contact).

.. note::

   For slab-search adsorbate types (``surface_adsorbate``, and any
   ``*_adsorbate`` type where the slab top layers are the search core), metal
   cores are rejected up front: the mobile core **is** the supported slab top.
   Pass adsorbates only (``core_symbols=[]``).

The bond cutoff resolves the same way at every gate: explicit
``connectivity_factor``, then ``ClusterAdsorbateConfig``, then
``SurfaceSystemConfig``, then ``1.2``. The value may be a float or a
per-element/pair dict. Clashes are a different scale: kept structures use
``0.7`` times the covalent sum, and nothing can go below the ``0.4`` hard cap.

Minima pair selection
---------------------

Before NEB, endpoints are chosen by
:func:`~scgo.ts_search.transition_state_io.select_structure_pairs`. Hard gates
(``energy_gap_threshold``, ``max_endpoint_mismatch``, ``pair_core_rms_max``) and
soft ranking (``pair_score_*``) are documented under **Pair selection** in
:doc:`/parameters`. Defaults come from
:func:`~scgo.pair_selection_defaults.pair_selection_param_defaults`.

``max_pairs`` is the NEB budget. Presets with ``max_endpoint_mismatch`` set
screen candidates by IDPP/geometry profile (even when ``max_pairs=None``) and,
for positive ``max_pairs``, oversample the select pool monotonically to
``min(10 * max_pairs, max(2 * max_pairs, 50))`` (then re-rank) via
:func:`~scgo.ts_search.transition_state_io.resolve_ts_pair_select_cap`. Bare
``gas_cluster`` does not unless ``max_endpoint_mismatch`` is set. See **Budget
and oversampling** in :doc:`/parameters`.

Pairing regimes per system type (intentional):

- ``surface_cluster`` uses the **bare-surface** regime: no core-RMS gate;
  distinctness and mismatch gates only.
- On ``surface_adsorbate`` runs with an inferred top-layer mobile block, the
  inferred block is gated by ``pair_core_rms_max`` (default ``"auto"``,
  ``0.88 * d_cov`` on surfaces). Whole layer shifts can legitimately exceed
  this; pass an explicit float or ``None`` to relax.

.. note::

   The clash prescreen is a covalent scale and does not grow with the number
   of mobile atoms. Default ``"auto"`` ``max_endpoint_mismatch`` and
   ``pair_core_rms_max`` scale with the active block's mean covalent bond
   diameter ``d_cov``, while explicit numeric overrides remain absolute Å.

.. note::

   Optimized NEB bands are compared with plain Cartesian image differences;
   minimum-image distances apply at interpolation and at the gates only.

Surface NEB path preparation
----------------------------

For slab prefixes (``n_slab > 0``) or exactly two periodic axes,
:func:`~scgo.ts_search.neb_interpolation.interpolate_path` uses surface PBC
alignment (not gas Kabsch):

- One shared in-plane lattice image per bonded mobile fragment, ranked by
  Cartesian displacement. Minimum-image scores cannot see that shift, and a
  per-atom wrap would split a fragment that straddles the cell. Lone adatoms
  still wrap by minimum image. Discrete 2D Bravais :math:`SL_2(\mathbb{Z})`
  proper rotations (plus nonsymmorphic sublattice fractional shifts, centered
  on the circular fractional slab reference) validated on slab atoms then
  compete; continuous in-plane Kabsch is never applied on periodic slabs so
  supported-cluster registry and covalent slab boundaries stay intact.
- Continuous :math:`\mathbb{R}^3` unwrapping of intact mobile moieties, lone
  adatoms, and unfixed top-layer slab atoms into the reactant frame
  (:func:`~scgo.ts_search.neb_surface.consistent_product_positions`), paired
  with continuous linear seeding and constrained periodic IDPP (``mic=True``)
  so bonded fragments never split across a cell boundary while intra-image
  distances retain full periodic minimum-image geometry.
- If a symmetry copy's product single-point drifts more than ``0.1`` eV from
  the stored GO minimum, the band is skipped.

Gas clusters (no slab, including a 3D vacuum box) are unchanged. See
:mod:`scgo.ts_search.neb_surface`.

NEB pre-screen gates
--------------------

Before any NEB optimization,
:func:`~scgo.ts_search.neb_interpolation.validate_initial_neb_path` runs for
every system type, and
:func:`~scgo.ts_search.neb_interpolation.validate_initial_neb_energy_profile`
runs whenever any energy-profile or mismatch threshold
(``max_endpoint_mismatch``, ``min_saddle_prominence``, or
``neb_max_spurious_barrier``) is set:

- ``validate_initial_neb_path`` always checks that the aligned endpoints are
  actually distinct (maximum mobile displacement at least
  :func:`~scgo.ts_search.neb_interpolation.resolve_min_neb_endpoint_displacement`,
  ``~0.11 * d_cov`` clipped to ``[0.15, 0.35]`` Å; a label-swap or symmetry
  image of the same minimum has no transition path) and that interior images do
  not clash (any mobile–mobile or mobile–slab pair closer than
  ``neb_prescreen_clash_distance`` times its covalent sum).
  An upper aligned endpoint-displacement gate also runs when
  ``max_endpoint_mismatch`` is set.
- ``validate_initial_neb_energy_profile`` checks the barrier cap
  (``neb_max_spurious_barrier``) plus endpoint drift and
  ``min_saddle_prominence`` when endpoint energies are available, on both
  serial and parallel backends (including bare ``gas_cluster``).

Per-system-type defaults:

.. list-table::
   :widths: 30 22 22 22 22
   :header-rows: 1

   * - Preset
     - ``neb_prescreen_clash_distance``
     - ``min_saddle_prominence``
     - ``neb_max_spurious_barrier``
     - ``max_endpoint_mismatch``
   * - Bare gas
     - 0.4
     - 0.05
     - 8.0
     - ``None`` (clash and energy-profile screens active; upper displacement cap disabled)
   * - Surface cluster
     - 0.4
     - 0.05
     - 12.0
     - ``"auto"`` (``1.00 * d_cov``)
   * - Bare surface
     - 0.4
     - 0.05
     - 12.0
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)
   * - Gas adsorbate
     - 0.4
     - 0.05
     - 8.0
     - ``"auto"`` (``0.75 * d_cov``)
   * - Surface cluster adsorbate
     - 0.4
     - 0.05
     - 8.0
     - ``"auto"`` (``1.00 * d_cov``)
   * - Surface adsorbate
     - 0.4
     - 0.05
     - 8.0
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)

``neb_prescreen_clash_distance`` is a covalent scale, the same 0.4 for every
preset. Prominence and the barrier cap are in eV. ``max_endpoint_mismatch``
resolves in Å from ``d_cov`` when ``"auto"`` (or takes an explicit float in Å).

Transition-state vibrational characterization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every converged interior saddle is characterized on its active constrained
manifold by :func:`~scgo.ts_search.neb_surface.constrained_vibrational_spectrum`,
recording ``n_imaginary_modes`` (modes below the mass-scaled cutoff
``-15.0 * min(1, sqrt(20 / mu)) cm^-1``, where ``mu`` is the harmonic-mean
mobile atomic mass in amu), ``ts_imaginary_freq_cm``, and
``ts_mode_tangent_overlap``. Frozen ``FixAtoms`` degrees of freedom,
``FixBondLengths`` holonomic bonds (with exact Riemannian geodesic curvature
``-lambda * grad^2 g``), and the six free-gas Eckart modes (gated at
``250.0 * min(1, sqrt(20 / mu)) cm^-1``) are projected out before
diagonalization.

All three MLIP calculators supply analytical backpropagation Hessians via
``get_hessian(atoms)`` (and :meth:`~scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer.get_hessian`):

- **MACE**: ``float64`` backpropagation Hessian plus chunked ``float64``
  ``r²SCAN-D3(BJ)`` dispersion Hessian when dispersion is active.
- **UMA**: FairChem non-Nitro ``eSCN`` second-derivative graph
  (``tf32=False``, ``hessian_vmap=False``).
- **UPET**: ``AtomisticModel`` backpropagation under ``SDPBackend.MATH`` (exact
  second derivatives ``d²E / dx_i dx_j`` for conservative models and
  symmetrized analytical force Jacobians ``-dF_i / dx_j`` when
  ``non_conservative=True``).

When no analytical ``get_hessian`` is available (for example classical ASE
calculators such as ``EMT`` or custom ``ModelInterface`` potentials without a
``get_hessian`` hook), SCGO falls back automatically to central finite
differences of raw unconstrained forces (``FD_DELTA_A = 0.002`` Å) for up to
``HESSIAN_MAX_MOBILE = 12`` mobile atoms.

Constraint model
----------------

Slab fixation
~~~~~~~~~~~~~

Configured via :class:`~scgo.surface.config.SurfaceSystemConfig`:

- ``fix_all_slab_atoms=True`` (default),
- ``n_relax_top_slab_layers=N``, or
- ``n_fix_bottom_slab_layers=L-N``.

Applied by :func:`~scgo.surface.constraints.attach_slab_constraints` and
:func:`~scgo.surface.constraints.attach_slab_constraints_from_surface_config`.
Layer membership is clustered from the unrelaxed reference ``config.slab``
positions rather than the current relaxed or interpolated coordinates, so
buckled top-layer atoms in GO and NEB stay mobile instead of splitting into an
extra layer that freezes the rest of the sheet. Existing non-``FixAtoms``
constraints (for example adsorbate ``FixBondLengths``) are kept when slab
fixation is refreshed.

Core freeze
~~~~~~~~~~~

For ``gas_cluster_adsorbate`` and ``surface_cluster_adsorbate`` workflows,
setting ``freeze_core_geometry=True`` (optionally paired with ``reference_core``
in ``go_params``) pins ``[fixed_slab | core]`` via ``FixAtoms``
(:func:`~scgo.cluster_adsorbate.constraints.attach_core_fixatoms`) across GO
initialization, adsorbate-only GA/BH moves, IDPP subset interpolation, and NEB
endpoint alignment/polish
(:func:`~scgo.ts_search.neb_alignment.align_and_polish_frozen_core_pair`). On
batched TorchSim runs, those ``FixAtoms`` indices map directly to
``torch_sim.constraints.FixAtoms``.

At a lower level, ``fix_core=True`` in
:func:`~scgo.cluster_adsorbate.relax.relax_metal_cluster_with_adsorbate` freezes
core indices ``0..n_core-1`` via ``FixAtoms`` for standalone gas-phase
relaxations.

Adsorbate rigidity
~~~~~~~~~~~~~~~~~~

``freeze_adsorbate_internal_geometry`` triggers
:func:`~scgo.cluster_adsorbate.constraints.attach_adsorbate_internal_geometry_constraints`,
which attaches **one** combined ``FixBondLengths`` across all adsorbate
fragments (replacing any prior ``FixBondLengths`` while preserving ``FixAtoms``
and other constraint types). Per fragment, it selects a **full-row-rank greedy
shortest-first independent distance basis** (``3n - 6`` pairs for non-planar 3D
fragments, ``2n - 3`` for planar ``n >= 4``, and ``n - 1`` for linear
``n >= 3``) so covalent bonds are prioritized and SHAKE avoids singular or
redundant constraints. Note that collinear bending (linear ``n >= 3``) and
planar out-of-plane modes (planar ``n >= 4``) have zero first-order distance
gradient and therefore are not frozen to first order by pairwise distance
constraints alone. Those constraints survive slab re-freezing. On batched
TorchSim GPU relaxations and NEB runs, ASE ``FixBondLengths`` is mapped to
:class:`~scgo.calculators.torchsim_constraints.TorchSimFixBondLengths`, which
enforces coupled bond lengths via convergent iterative SHAKE (Newton-PCG
Lagrange multipliers) and RATTLE force projection while honoring ``FixAtoms``
endpoints as infinitely massive (``inv_mass = 0``).

Tunables and floors
-------------------

Placement and steric room
~~~~~~~~~~~~~~~~~~~~~~~~~

- ``height_min`` / ``height_max``: ``None`` derives the steric floor through
  the bond cutoff. Explicit values are intersected with that window.
- ``blmin_ratio`` and ``structure_min_distance_factor``: ``0.7``. Placement
  does not go below this. The ``0.4`` hard cap is the prefilter and the NEB
  prescreen only.

Connectivity and legal topology
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Distances are ``scale * (r_i + r_j)`` from the ASE Cordero radii.

- ``CONNECTIVITY_FACTOR``: ``1.2``. Bonded when ``d <= threshold``. Precedence
  is above. A float, an element dict (missing symbols use ``1.2``), or a pair
  key ``"Pt-C"`` / ``("Pt", "C")`` that overrides the element form.
- ``BLMIN_RATIO_DEFAULT``: ``0.7``. Steric floor for growth, seeds, GA
  offspring, deposition, adsorbate placement, and stored minima. Clash when
  ``d < threshold``.
- ``CLASH_HARD_CAP_FACTOR``: ``0.4``. Prefilter and NEB image prescreen.
  :func:`~scgo.system_types.connectivity_factor.effective_clash_factor` raises
  anything smaller to this value.
- ``BOND_LENGTH_SCALE``: ``1.0``. Placement targets and template
  nearest-neighbor lengths are the covalent sum.

Example: ``{"Pt": 1.2, "C": 1.2, "Pt-C": 1.8}``. The same pair form loosens
H–H. At 1.2, H2 is bonded (inclusive at 0.744 Å) and fcc second neighbors are
not. bcc Fe's second neighbor stays inside that cutoff.

Surface contact and penetration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Penetration tolerance: ``0.1`` Å below the nominal slab top.
- Slab contact uses the same bond thresholds, hydrogen included. On a mixed
  top layer a mobile atom touches the slab when any top-layer atom is inside
  that pair's cutoff.
- The top-layer window is one covalent diameter of the largest slab species
  (``SURFACE_LAYER_THICKNESS_SCALE = 2.0``).

MIC semantics
-------------

Gas always uses ``use_mic=False``. Surface derives it from
``SurfaceSystemConfig.comparator_use_mic``, resolved by
:func:`~scgo.system_types.resolve_structure_mic`. It returns ``False`` for
non-surface systems and raises if the system is surface-based but
``surface_config`` is ``None``.
