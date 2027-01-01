Transition-state search and NEB
===============================

SCGO locates transition states between previously discovered GO minima using
nudged elastic band (NEB) with automatic endpoint pairing, periodic surface
path preparation, pre-screen gates, and constrained Hessian verification.

Most runs only need ``get_ts_search_params(system_type=...)`` plus
``max_pairs`` (and ``surface_config`` on surfaces). Unknown keys in
``ts_params`` fail fast with :class:`~scgo.exceptions.SCGOValidationError`.

TS parameters
-------------

Passed as ``ts_params`` to ``run_ts_search``, ``run_ts_campaign``,
``run_go_ts``, and ``run_go_ts_campaign`` (deep-merged onto
:func:`~scgo.param_presets.get_ts_search_params`). Direct calls to
:func:`~scgo.ts_search.run_transition_state_search` inherit the same
per-system-type defaults (:func:`~scgo.param_presets.get_ts_defaults`).

Core, pairing, and verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 30 18 52
   :header-rows: 1

   * - Key
     - Default
     - Meaning
   * - ``calculator`` / ``calculator_kwargs``
     - ``"MACE"`` / backend defaults
     - TS backend and options from
       :func:`~scgo.param_presets.default_calculator_kwargs` (inherited from
       ``go_params`` in ``run_go_ts*`` unless ``ts_params`` overrides
       ``calculator``)
   * - ``surface_config`` / ``cluster_adsorbate_config``
     - ``None``
     - Surface config (required on surface types) and optional adsorbate config
   * - ``seed``
     - ``None``
     - Random seed (must agree with ``seed=`` / ``go_params["seed"]``)
   * - ``max_pairs``
     - ``None``
     - Max endpoint pairs evaluated with NEB (``None`` = all survivors)
   * - ``energy_gap_threshold``
     - ``2.0`` (``gas_cluster``), ``4.0`` (``surface_cluster``, ``surface``), ``0.75`` (adsorbate types)
     - Hard max energy gap between endpoints (eV)
   * - ``use_torchsim`` / ``torchsim_params``
     - ``True`` (MLIPs) / ``None``
     - Enable TorchSim NEB (automatically ``False`` for EMT) and optional relaxer overrides
   * - ``dedupe_minima`` / ``minima_energy_tolerance``
     - ``True`` / ``"auto"``
     - Filter duplicate GO minima before pairing using GO uniqueness (:doc:`/uniqueness`)
   * - ``dedupe_ts`` / ``ts_energy_tolerance``
     - ``True`` / ``"auto"``
     - Filter duplicate converged saddles into ``final_unique_ts/``
   * - ``similarity_tolerance`` / ``similarity_pair_cor_max``
     - ``0.05`` / ``"auto"``
     - Shape cutoffs for TS uniqueness and endpoint distinctness
       (``similarity_pair_cor_max="auto"`` ≈ ``0.0368 * d_cov``, ``0.1`` Å at Pt scale)
   * - ``tag_ts_in_db``
     - ``True``
     - Tag unique successful saddles in GO databases for resume/loading
   * - ``connectivity_factor``
     - ``None``
     - Bond-cutoff spec (float or element/pair dict; falls back to config → ``1.2``)
   * - ``allow_cluster_fragmentation``
     - ``True`` (surface bare & ``surface_adsorbate``) / ``False`` (other)
     - Allow multiple disconnected mobile subgroups on surfaces during NEB
   * - ``allow_adsorbate_surface_detachment``
     - ``False``
     - Allow adsorbate-only subgroups on the slab without cluster contact
   * - ``enforce_adsorbate_subgraph_integrity``
     - ``True``
     - Require each adsorbate fragment to stay internally connected
   * - ``ts_target_mode``
     - ``"any"``
     - ``"any"``, ``"adsorbate_repositioning"``, or ``"nanoparticle_restructuring"``
       on ``*_cluster_adsorbate`` (gates both pairing and post-NEB saddle mode)
   * - ``freeze_core_geometry``
     - ``False``
     - Pin nanoparticle core via ``FixAtoms`` across band images on
       ``*_cluster_adsorbate`` (incompatible with ``"nanoparticle_restructuring"``)
   * - ``pair_core_rms_max``
     - ``"auto"`` (adsorbate) / ``None`` (bare)
     - Hard max core RMS (Å): ``0.72 * d_cov`` in gas, ``0.88 * d_cov`` on
       surfaces under ``ts_target_mode="any"``
   * - ``pair_core_rms_min`` / ``pair_ads_hop_min`` / ``pair_ads_hop_max``
     - ``None``
     - Optional explicit bounds (Å) on core RMS and adsorbate hop distance
   * - ``pair_score_gap_center`` / ``pair_score_gap_width`` / ``pair_score_cum_scale`` / ``pair_score_mismatch_scale`` / ``pair_score_core_rms_scale``
     - ``"auto"``
     - Soft ranking scales (derived from surviving-pool quantiles anchored by ``d_cov``)
   * - ``pair_score_w_gap`` / ``pair_score_w_distinct`` / ``pair_score_w_mismatch`` / ``pair_score_w_core``
     - System-dependent (sum to 1.0)
     - Soft ranking weights (bare: ``0.45 / 0.30 / 0.25 / 0.0``; adsorbate:
       ``0.25 / 0.20 / 0.25 / 0.30``)
   * - ``require_first_order_saddle``
     - ``True``
     - Reject saddles with ``n_imaginary_modes != 1`` or failed verification
   * - ``hessian_max_mobile``
     - ``12``
     - Mobile-atom cap for finite-difference Hessian fallback (``None`` = unlimited;
       analytical MLIP Hessians ignore this cap)
   * - ``write_timing_json``
     - ``False``
     - Write ``{ts_run_dir}/timing.json`` (and GO+TS rollup in ``run_go_ts*``)

NEB band, interpolation, and batching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Across all six system types, ``neb_n_images``, ``neb_spring_constant``,
``neb_steps``, ``torchsim_max_steps``, and ``parallel_neb_max_batch_atoms``
default to ``"auto"`` and resolve from the **mobile-only** composition, aligned
arc length, and mean covalent bond diameter ``d_cov`` via
:func:`~scgo.ts_search.neb_interpolation.resolve_neb_band_params` (frozen slab
atoms never inflate ``neb_steps``).

.. list-table::
   :widths: 30 18 52
   :header-rows: 1

   * - Key
     - Default
     - Meaning
   * - ``neb_n_images``
     - ``"auto"``
     - Interior images (from arc length and ``d_cov``, ``[5, 11]`` bare / ``[7, 11]`` adsorbate)
   * - ``neb_steps`` / ``torchsim_max_steps``
     - ``"auto"``
     - Max NEB steps (floored at ``800`` bare gas, ``1400`` bare surface, ``2500`` adsorbate)
   * - ``neb_fmax`` / ``torchsim_fmax``
     - ``0.05``
     - Force convergence (eV/Å); keep equal unless intentionally diverging
   * - ``neb_spring_constant``
     - ``"auto"``
     - Elastic spring constant (eV/Å², scaled as ``~1 / d_cov²``)
   * - ``neb_climb``
     - ``True``
     - Climbing-image NEB (runs a coarse Stage-1 pre-relax at
       ``max(neb_fmax, 0.30)`` eV/Å before climbing, except shallow adsorbate
       hops with IDPP barrier ``< 0.30`` eV which climb from step 0)
   * - ``use_parallel_neb``
     - ``True`` (MLIPs) / ``False`` (other)
     - Optimize multiple bands concurrently via TorchSim ``InFlightAutoBatcher``
   * - ``parallel_neb_max_bands`` / ``parallel_neb_max_batch_atoms``
     - ``None`` / ``"auto"``
     - Concurrent band cap and total atom budget; ``"auto"`` calibrates to
       ~70% free CUDA VRAM with automatic OOM backoff (both caps apply if set)
   * - ``max_endpoint_mismatch``
     - ``None`` (bare gas) / ``"auto"`` (others)
     - Upper geometric mismatch gate (Å, ``"auto"`` scales with ``d_cov``); also
       enables IDPP screening and oversampling
   * - ``neb_prescreen_clash_distance``
     - ``0.4``
     - Covalent clash scale for interior images before NEB
   * - ``min_saddle_prominence``
     - ``0.05``
     - Minimum interior energy prominence (eV) above both endpoints
   * - ``neb_max_spurious_barrier``
     - ``8.0`` / ``12.0`` (``surface_cluster``, ``surface``)
     - Max allowed IDPP / final barrier (eV) before rejecting as discontinuous
   * - ``neb_align_endpoints``
     - ``True``
     - Align endpoints before interpolation
   * - ``neb_interpolation_mic`` / ``neb_surface_cell_remap``
     - ``False`` (gas) / ``True`` (surface)
     - Periodic minimum-image interpolation and in-plane lattice-image remapping
   * - ``neb_surface_max_lattice_shift``
     - ``1``
     - Max integer in-plane cell shift searched per periodic axis
   * - ``neb_interpolation_method`` / ``neb_tangent_method``
     - ``"idpp"`` / ``"improvedtangent"``
     - Path interpolation and NEB tangent scheme
   * - ``neb_perturb_sigma``
     - ``0.0``
     - Optional Gaussian coordinate perturbation on interior images (Å)
   * - ``neb_interpolation_bond_tolerance_a``
     - ``0.5``
     - Warning threshold (Å) if interpolated images stretch ``FixBondLengths``
       (rigid-fragment endpoint agreement uses ``0.05`` Å)
   * - ``layer_cluster_threshold_ang``
     - ``"auto"``
     - Slab layer-clustering threshold (Å) for endpoint ``FixAtoms`` attachment
   * - ``binding_penetration_tolerance_a``
     - ``0.1``
     - Post-NEB penetration tolerance below nominal slab top (Å)

Pair selection and oversampling
-------------------------------

Before any NEB force evaluation,
:func:`~scgo.ts_search.transition_state_io.select_structure_pairs`
(defaults from :func:`~scgo.pair_selection_defaults.pair_selection_param_defaults`):

1. Loads and optionally deduplicates GO minima (laid out ``[slab | core | adsorbate]``).
2. Enumerates candidate pairs and applies **hard gates** by regime:

   - **Bare** (``gas_cluster``, ``surface_cluster``, ``surface``): fingerprint
     the full mobile region; skip similar pairs; gate on ``energy_gap_threshold``
     and optional ``max_endpoint_mismatch`` (no core-RMS gate).
   - **Adsorbate + core** (``gas_cluster_adsorbate``, ``surface_cluster_adsorbate``):
     fingerprint the core only (similar cores are kept so site hops survive);
     gate on ``energy_gap_threshold``, ``max_endpoint_mismatch``, and
     ``pair_core_rms_max`` (gas cores use fingerprint matching + Kabsch alignment;
     slab cores stay in the lab frame).
   - **Adsorbate-only slab** (``surface_adsorbate``): gate adsorbate travel via
     ``max_endpoint_mismatch`` and inferred mobile-slab block via
     ``pair_core_rms_max`` (set ``None`` or a larger float if whole-layer shifts
     are expected).

3. Soft-ranks survivors using ``pair_score_*`` (only affects selection when
   truncated by a cap).
4. **Oversampling & IDPP screen:** Whenever ``max_endpoint_mismatch`` is set
   (all five surface/adsorbate presets, or bare gas with an explicit cap),
   :func:`~scgo.ts_search.transition_state_io.resolve_ts_pair_select_cap`
   oversamples the pool to ``min(10 * max_pairs, max(2 * max_pairs, 50))`` for
   positive ``max_pairs`` (or screens all survivors when ``max_pairs=None``),
   ranks paths by two-tier interior IDPP profile (clear barriers ``>= 0.35`` eV
   first by ascending prominence, then shallow ``0.05..0.35`` eV by descending
   prominence), and truncates to ``max_pairs`` before running NEB.

Per-system-type pairing and pre-screen defaults:

.. list-table::
   :widths: 26 16 14 26 18
   :header-rows: 1

   * - System type
     - ``energy_gap_threshold``
     - ``neb_max_spurious_barrier``
     - ``max_endpoint_mismatch``
     - Oversample select?
   * - ``gas_cluster``
     - ``2.0`` eV
     - ``8.0`` eV
     - ``None``
     - No (unless set)
   * - ``surface_cluster``
     - ``4.0`` eV
     - ``12.0`` eV
     - ``"auto"`` (``1.00 * d_cov``)
     - Yes
   * - ``surface``
     - ``4.0`` eV
     - ``12.0`` eV
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)
     - Yes
   * - ``gas_cluster_adsorbate``
     - ``0.75`` eV
     - ``8.0`` eV
     - ``"auto"`` (``0.75 * d_cov``)
     - Yes
   * - ``surface_cluster_adsorbate``
     - ``0.75`` eV
     - ``8.0`` eV
     - ``"auto"`` (``1.00 * d_cov``)
     - Yes
   * - ``surface_adsorbate``
     - ``0.75`` eV
     - ``8.0`` eV
     - ``"auto"`` (``2.00 * max(d_cov, 1.50)``)
     - Yes

All six presets share ``neb_prescreen_clash_distance=0.4`` (covalent scale) and
``min_saddle_prominence=0.05`` eV.

Surface path preparation and pre-screen gates
---------------------------------------------

For slabs (``n_slab > 0``) or 2D-periodic cells,
:func:`~scgo.ts_search.neb_interpolation.interpolate_path` uses periodic surface
alignment (:mod:`scgo.ts_search.neb_surface`) rather than free-gas Kabsch:

- **Moieties & discrete slab symmetry:** Each bonded mobile fragment uses one
  shared in-plane lattice image (lone adatoms wrap by minimum image); discrete
  2D Bravais :math:`SL_2(\mathbb{Z})` proper rotations and nonsymmorphic
  sublattice shifts validated on slab atoms compete. Continuous in-plane Kabsch
  is never applied, preserving registry. Any symmetry copy whose product energy
  drifts more than ``0.1`` eV from the stored minimum is skipped.
- **Continuous unwrapping:** Intact mobile moieties, lone adatoms, and unfixed
  top-layer slab atoms are unwrapped into the reactant :math:`\mathbb{R}^3`
  frame (:func:`~scgo.ts_search.neb_surface.consistent_product_positions`)
  before linear seeding and constrained periodic IDPP (``mic=True``).
- **Pre-screen gates:** Every system type runs
  :func:`~scgo.ts_search.neb_interpolation.validate_initial_neb_path` (minimum
  mobile displacement ``~0.11 * d_cov`` clipped to ``[0.15, 0.35]`` Å, interior
  clash check at ``0.4``, and optional upper ``max_endpoint_mismatch``) and
  :func:`~scgo.ts_search.neb_interpolation.validate_initial_neb_energy_profile`
  (spurious barrier cap, endpoint drift, and ``min_saddle_prominence``).

Saddle vibrational verification and mechanism diagnostics
---------------------------------------------------------

Every converged interior saddle is characterized on its active constrained
manifold by :func:`~scgo.ts_search.neb_surface.constrained_vibrational_spectrum`,
projecting out ``FixAtoms``, ``FixBondLengths`` (with Riemannian geodesic
curvature ``-lambda * grad² g``), and the six free-gas Eckart modes (gated at
``250.0 * min(1, sqrt(20 / mu))`` cm⁻¹):

- **Analytical Hessians (all 3 MLIPs):** MACE (``float64`` backprop + chunked
  ``r²SCAN-D3(BJ)`` Hessian), UMA (FairChem non-Nitro ``eSCN`` second
  derivatives), and UPET (``AtomisticModel`` under ``SDPBackend.MATH``,
  exact ``d²E`` or symmetrized force Jacobian when ``non_conservative=True``).
- **Finite-difference fallback:** Classical/custom potentials without
  ``get_hessian`` fall back to unconstrained ``0.002`` Å central finite
  differences up to ``hessian_max_mobile`` mobile atoms (default ``12``).
- **First-order saddle gate:** Modes below the mass-scaled cutoff
  ``-15.0 * min(1, sqrt(20 / mu))`` cm⁻¹ count toward ``n_imaginary_modes``
  (with harmonic-mean mobile mass ``mu`` in amu). When
  ``require_first_order_saddle=True`` (default), pairs with
  ``n_imaginary_modes != 1`` or failed verification are marked
  ``status="failed"``.
- **Mechanism diagnostics** (``*_cluster_adsorbate``): Finalize records
  ``ts_mechanism`` (``"adsorbate_repositioning"``,
  ``"nanoparticle_restructuring"``, or ``"coupled"``), endpoint/TS displacements
  (``endpoint_core_rms``, ``endpoint_ads_hop``, ``ts_core_rms``), and
  lowest-mode weights (``ts_mode_core_weight``, ``ts_mode_adsorbate_weight``).
  When ``ts_target_mode != "any"``, a mismatched mechanism fails the pair.

All recorded fields in ``neb_{i}_{j}_metadata.json`` are summarized in
:doc:`/output_layout`.
