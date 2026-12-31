Output Layout
=============

This page documents the on-disk directory structure created by SCGO runs.

Path Keys
---------

The ``path_key`` is a filesystem-safe identifier combining:

- Nanoparticle formula (for example ``Pt5``)
- Each adsorbate fragment in order (for example ``OH``, ``OH`` → ``OH_OH``)
- ``surface_config.name`` when a surface is used (default ``"slab"``;
  ``make_graphite_surface_config`` sets ``name="graphite"``)

Examples: ``Pt5``, ``Pt5_OH_OH``, ``Pt5_OH_OH_graphite``, ``defected_graphite``,
``OH_n_doped_graphite``.

Chemical composition matching uses ASE-style formulas (for example ``H2O2Pt5``).

Output directories
------------------

Every runner resolves a single **campaign root** from ``output_dir``. GO writes
``{root}/{path_key}_searches/`` and TS writes ``{root}/{path_key}_ts_results/``
as siblings (passing an existing ``*_searches/`` or ``*_ts_results/`` directory
infers its parent as the campaign root):

.. list-table::
   :widths: 22 28 50
   :header-rows: 1

   * - Runner
     - ``output_dir`` is
     - Default when omitted
   * - ``run_go``
     - Campaign root → ``{root}/{path_key}_searches/`` (or an existing ``*_searches/`` path directly)
     - ``{path_key}_searches/`` in the current working directory
   * - ``run_go_campaign``
     - The shared campaign root; each composition → ``{root}/{path_key}_searches/``
     - Each composition → ``{path_key}_searches/`` in CWD (no shared parent)
   * - ``run_go_ts``
     - Campaign root → ``{root}/{path_key}_searches/`` and ``{root}/{path_key}_ts_results/``
     - ``scgo_runs/{path_key}_{calculator_slug}/`` (see ``output_root`` / ``output_stem`` below)
   * - ``run_go_ts_campaign``
     - Campaign root; each composition → ``{root}/{path_key}_searches/`` + ``{root}/{path_key}_ts_results/`` (sibling shape)
     - ``scgo_runs/go_ts_campaign_{calc}/``
   * - ``run_ts_search``
     - Campaign root (or an existing ``*_searches/`` path; parent is inferred)
     - CWD; minima from ``{path_key}_searches/``, TS to ``{path_key}_ts_results/``
   * - ``run_ts_campaign``
     - Shared campaign root for all compositions (or an existing ``*_searches/`` path; parent is inferred)
     - CWD per composition

``output_root`` and ``output_stem`` (``run_go_ts`` / ``run_go_ts_campaign`` only):
when ``output_dir`` is omitted, the default root is
``{output_root or ./scgo_runs}/{output_stem or path_key}_{calculator_slug}/``
(for example ``examples/results/pt5_gas_mace/``).

``searches_dir`` (``run_ts_search`` only): explicit path to a GO searches
directory; the campaign root becomes ``searches_dir.parent``.

**Example: ``run_go_ts`` with ``output_root`` / ``output_stem``**

.. code-block:: text

   results/pt5_gas_mace/
   ├── go_ts_timing.json              # optional ({path_key}_go_ts_timing.json in run_go_ts_campaign)
   ├── Pt5_searches/
   │   ├── run_20260703_120000_123456/
   │   │   ├── metadata.json
   │   │   ├── timing.json              # optional (write_timing_json=True)
   │   │   └── ga_go.db
   │   ├── results_summary.json
   │   └── final_unique_minima/
   └── Pt5_ts_results/
       ├── run_20260703_130000_654321/
       │   ├── metadata.json
       │   ├── timing.json              # optional (write_timing_json=True)
       │   └── pair_0_1/
       │       └── neb_0_1_metadata.json
       ├── results_summary.json
       ├── ts_network_metadata.json
       └── final_unique_ts/
           └── final_unique_ts_summary.json

**Example: surface adsorbate campaign** (``Pt5`` + 2×``OH`` on graphite):

.. code-block:: text

   results/pt5_2oh_graphite_mace/
   ├── Pt5_OH_OH_graphite_searches/
   │   ├── run_*/
   │   ├── results_summary.json
   │   └── final_unique_minima/
   │       └── Pt5_OH_OH_graphite_minimum_01_<run_id>.xyz
   └── Pt5_OH_OH_graphite_ts_results/
       ├── run_*/
       ├── results_summary.json
       └── final_unique_ts/
           └── Pt5_OH_OH_graphite_ts_01.xyz

**Example: ``run_go_campaign`` with** ``output_dir="benchmark/results"``:

.. code-block:: text

   benchmark/results/
   ├── Pt4_searches/
   ├── Pt5_searches/
   └── Pt6_searches/

**Example: gas-phase MLIP benchmark default** (``benchmark_Pt.py``):

.. code-block:: text

   benchmark/results/
   └── pt5_mace_mace_matpes_0/
       └── Pt5_searches/
           └── run_<timestamp>/

On-disk layout
--------------

Run IDs
~~~~~~~

Each invocation uses ``run_YYYYMMDD_HHMMSS_ffffff`` (microsecond granularity,
UTC-based):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Runner
     - ``run_id`` behavior
   * - ``run_go``
     - One new ``run_*`` per call under ``{path_key}_searches/``
   * - ``run_go_campaign``
     - One shared ``run_id`` for all compositions (override with ``run_id=``)
   * - ``run_ts_search`` / ``run_go_ts``
     - TS mints a fresh ``run_*`` under ``{path_key}_ts_results/`` (independent of GO).
       Re-running :func:`~scgo.ts_search.run_transition_state_search` with the same
       ``run_id`` skips pairs whose ``neb_{pair_id}_metadata.json`` already has
       ``status="success"``.

Repeat ``run_go`` to add sibling ``run_*`` epochs; SCGO merges prior minima
via database discovery and deduplication. When a subsequent ``clean=False``
search yields zero valid minima, existing campaign exports under
``final_unique_minima/`` and prior DB tags are preserved. Passing
``clean=True`` starts a fresh campaign export: stale files under
``final_unique_minima/`` are pruned and ``final_unique_minimum`` tags on
matching-composition prior ``run_*`` databases in ``output_dir`` are cleared so
downstream loaders (such as :func:`~scgo.runner_api.run_ts_search`) stay synchronized.
:func:`~scgo.metadata.run_dir.get_run_directories`
lists only datetime-pattern ``run_*`` dirs; custom IDs work at runtime but are
omitted by that helper.

Per-run files
~~~~~~~~~~~~~

Under each ``run_*`` directory:

- ``metadata.json``: composition, params snapshot, ``path_key``, and provenance
  header (``schema_version`` = 4, ``scgo_version``, ``created_at`` UTC ISO-8601
  with ``Z``—preserved across resumes with the same ``run_id``—``python_version``)
- ``ga_go.db`` / ``bh_go.db`` / ``simple_go.db``: optimizer database (GO only)
- ``timing.json``: optional wall-time breakdown (``write_timing_json=True``);
  includes ``run_id`` and the same provenance header (``schema_version`` = 4).
- ``pair_<i>_<j>/``: NEB artifacts, ``neb_{i}_{j}_metadata.json``, and optional
  ``timing_{i}_{j}.json`` per pair (TS only)

NEB pair metadata
~~~~~~~~~~~~~~~~~

Each ``neb_{pair_id}_metadata.json`` records barrier fields (``status``,
``ts_energy``, ``barrier_forward = ts_energy - reactant_energy``,
``barrier_reverse = ts_energy - product_energy``,
``barrier_height = ts_energy - min(reactant_energy, product_energy)`` — i.e.,
the barrier measured from the lower-energy / more stable endpoint —
``neb_converged``, …) plus saddle-verification, mechanism, and surface-band
fields written at finalize:

.. list-table::
   :widths: 32 68
   :header-rows: 1

   * - Field
     - Meaning
   * - ``saddle_verified``
     - ``True`` when the constrained Hessian confirmed a first-order saddle
       (``n_imaginary_modes == 1``), ``False`` when rejected or unavailable
       (marks the pair ``status="failed"`` when
       ``require_first_order_saddle=True``).
   * - ``fidelity_single_step``
     - ``True`` if bond-change images form one contiguous window containing
       the energy maximum with no interior local minimum; ``False`` if
       endpoints differ in bonding but that check fails; ``None`` if
       endpoints share the same mobile bond set.
   * - ``fidelity_energy_at_bond_change``
     - ``True`` if the global energy argmax lies in the bond-change region;
       ``False`` / ``None`` as above.
   * - ``n_imaginary_modes``
     - Constrained vibrational imaginary-mode count (modes below the mass-scaled
       cutoff ``−15.0 * min(1, sqrt(20 / mu))`` cm⁻¹, where ``mu`` is the
       harmonic-mean mobile atomic mass in amu) at the TS image on its active
       manifold (projecting ``FixAtoms``, ``FixBondLengths`` with Riemannian
       geodesic curvature, and free-gas Eckart modes). Computed analytically via
       backpropagation Hessians on MACE (+ r²SCAN-D3), UMA, and UPET, or via
       unconstrained ``0.002`` Å central finite differences for ≤ 12 mobile
       atoms on other potentials; ``None`` when unavailable.
   * - ``ts_imaginary_freq_cm``
     - Lowest constrained vibrational frequency (signed cm⁻¹) when below the
       mass-scaled ``−15.0 * min(1, sqrt(20 / mu))`` cm⁻¹ cutoff; else ``None``.
   * - ``ts_mode_tangent_overlap``
     - Unsigned inner-product alignment ``|v_0 · τ_int|`` (in ``[0, 1]``)
       between the lowest constrained Hessian mode and the mass-weighted NEB
       reaction chord projected onto the active internal subspace; ``None``
       when unavailable.
   * - ``ts_target_mode`` / ``freeze_core_geometry``
     - Requested cluster-adsorbate mechanism mode (``"any"``,
       ``"adsorbate_repositioning"``, or ``"nanoparticle_restructuring"``) and
       rigid-core flag recorded for traceability.
   * - ``ts_mechanism``
     - Classified cluster-adsorbate saddle mechanism
       (``"adsorbate_repositioning"``, ``"nanoparticle_restructuring"``, or
       ``"coupled"``) on ``gas_cluster_adsorbate`` and
       ``surface_cluster_adsorbate``; ``None`` on other system types. When an
       explicit ``ts_target_mode`` other than ``"any"`` is requested, a
       mismatched mechanism marks the pair ``status="failed"``.
   * - ``endpoint_core_rms`` / ``endpoint_ads_hop`` / ``ts_core_rms``
     - Core RMS displacement (Å) and maximum adsorbate-atom displacement (Å)
       between aligned endpoints, plus maximum core RMS displacement of the TS
       image from either endpoint; ``None`` outside ``*_cluster_adsorbate``.
   * - ``ts_mode_core_weight`` / ``ts_mode_adsorbate_weight``
     - Normalized Cartesian squared-displacement fractions (in ``[0, 1]``) of
       the lowest constrained vibrational mode on the nanoparticle core versus
       adsorbate atoms; ``None`` when unavailable.

Campaign-level files:

- ``results_summary.json``: run statistics and serializable TS pair results
- ``final_unique_minima/`` or ``final_unique_ts/``: unique-structure
  exports (see :doc:`/uniqueness`)
- ``ts_network_metadata.json``: minima connectivity graph (TS only)
- ``go_ts_timing.json`` (``run_go_ts``) or ``{path_key}_go_ts_timing.json`` per
  composition (``run_go_ts_campaign``): GO+TS pipeline rollup at the campaign
  root when timing JSON is enabled in ``go_params`` and/or ``ts_params``;
  includes ``current_go_run_id``, ``current_ts_run_id``, and relative paths to
  per-run ``timing.json`` files when present

See :mod:`scgo.utils.timing_report` for timing JSON layout.

.. _run-ids-and-provenance:

Provenance
~~~~~~~~~~

TS results record endpoint lineage in ``minima_provenance`` (in
``results_summary.json``, NEB metadata, and ``ts_network_metadata.json``):

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Field
     - Meaning
   * - ``schema_version`` / ``scgo_version`` / ``created_at`` / ``python_version``
     - Shared output-JSON provenance header on summaries, metadata, and timing
       files (``schema_version`` = 4). Optimizer databases use the pure ASE
       SQLite layout plus an explicit ``scgo_metadata`` schema stamp
       (``schema_version`` = 2); :func:`~scgo.metadata.db_stamp.is_scgo_db`
       requires both ``created_by == 'scgo'`` and an explicit integer
       ``schema_version`` in ``scgo_metadata`` (see
       :mod:`scgo.metadata.db_stamp`).
   * - ``path_key``
     - Component-aware directory identity (for example ``Pt5``,
       ``Pt5_OH_OH_graphite``, ``defected_graphite``). For slab-target types
       (``surface`` / ``surface_adsorbate`` with ``composition=[]``) this equals
       ``formula`` and always matches the directory.
   * - ``formula``
     - Chemical composition formula when non-empty; for slab-target types equals
       ``path_key``.
   * - ``run_id``
     - GO run that produced the endpoint minimum. Databases whose path is not
       under a recognizable ``run_*`` directory are skipped.
   * - ``source_db`` / ``source_db_relpath``
     - Optimizer database (basename and campaign-relative path)
   * - ``confid`` / ``gaid`` / ``systems_row_id``
     - Row identifiers in the GO database
   * - ``unique_id`` / ``final_id``
     - Dedup and final-export identifiers when present
   * - ``energy``
     - Endpoint energy at pairing time (eV)

Runner reference
~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 28 36 36
   :header-rows: 1

   * - Runner
     - Returns
     - Side-effect directories
   * - ``run_go``
     - list of (energy, Atoms) minima
     - ``{root}/{path_key}_searches/run_*/`` (optimizer DBs)
   * - ``run_go_campaign``
     - mapping ``path_key`` → minima list
     - ``{root}/{path_key}_searches/run_*/`` for each composition
   * - ``run_go_ts``
     - GO→TS summary dict
     - ``{root}/{path_key}_searches/`` + ``{root}/{path_key}_ts_results/`` siblings
   * - ``run_go_ts_campaign``
     - mapping ``path_key`` → summary dict
     - ``{root}/{path_key}_searches/`` + ``{root}/{path_key}_ts_results/`` siblings per composition
   * - ``run_ts_search``
     - list of TS result dicts
     - ``{root}/{path_key}_ts_results/run_*/``
   * - ``run_ts_campaign``
     - mapping ``path_key`` → TS result list
     - ``{root}/{path_key}_ts_results/run_*/`` per composition

``root`` is the campaign root documented above (``{output_dir}`` or, for
GO+TS defaults, ``{output_root or ./scgo_runs}/{output_stem or path_key}_{calc}``).

See :doc:`/quickstart` for usage examples and :doc:`/api/database` for database
access patterns.

Reading Results
---------------

To reload minima from completed searches without re-running GO:

.. code-block:: python

   from scgo import load_previous_run_results
   from scgo.database import load_reference_structures_cached

   minima = load_previous_run_results("Pt5_searches")
   # Or reload with TTL + file-fingerprint caching:
   refs = load_reference_structures_cached(
       "Pt5_searches", "**/*.db", composition=["Pt"] * 5
   )

Cache validation combines TTL with a lightweight filesystem fingerprint covering
each database file's resolved path and ``(mtime_ns, size)`` plus any companion
``-wal`` or ``-journal`` file's ``(mtime_ns, size)``, so cached reads invalidate
immediately when matching databases or their SQLite sidecar files are added,
removed, or updated.

See :doc:`/api/database` for HPC-oriented database access patterns.
