Output layout
=============

Directory layout, run IDs, provenance metadata, and result reloading for SCGO
runs.

Path keys
---------

``path_key`` is a filesystem-safe identifier joining the nanoparticle formula,
adsorbate fragments in order, and ``surface_config.name`` (default ``"slab"``;
graphite preset uses ``"graphite"``): e.g. ``Pt5``, ``Pt5_OH_OH``,
``Pt5_OH_OH_graphite``, ``defected_graphite``, ``OH_n_doped_graphite``.
Stoichiometry matching uses ASE formulas (e.g. ``H2O2Pt5``).

Output directories
------------------

Every runner resolves one **campaign root** from ``output_dir`` and places
``{root}/{path_key}_searches/`` (GO) and ``{root}/{path_key}_ts_results/`` (TS)
as siblings. Passing an existing ``*_searches/`` or ``*_ts_results/`` path
infers its parent as the campaign root:

.. list-table::
   :widths: 22 36 42
   :header-rows: 1

   * - Runner
     - When ``output_dir`` is set
     - Default when omitted
   * - ``run_go``
     - Campaign root (or direct ``*_searches/`` path)
     - ``./{path_key}_searches/``
   * - ``run_go_campaign``
     - Shared campaign root for all compositions
     - ``./{path_key}_searches/`` per composition
   * - ``run_go_ts``
     - Campaign root for GO + TS siblings
     - ``{output_root or ./scgo_runs}/{output_stem or path_key}_{calc}/``
   * - ``run_go_ts_campaign``
     - Shared campaign root for all GO + TS siblings
     - ``./scgo_runs/go_ts_campaign_{calc}/``
   * - ``run_ts_search``
     - Campaign root (or ``searches_dir`` → parent)
     - CWD (reads ``{path_key}_searches/``, writes ``{path_key}_ts_results/``)
   * - ``run_ts_campaign``
     - Shared campaign root for all compositions
     - CWD per composition

**Example:** ``run_go_ts`` tree (e.g. ``Pt5`` with ``output_root="results"``):

.. code-block:: text

   results/pt5_gas_mace/
   ├── go_ts_timing.json                 # optional ({path_key}_go_ts_timing.json in campaigns)
   ├── Pt5_searches/
   │   ├── run_20260703_120000_123456/
   │   │   ├── metadata.json
   │   │   ├── timing.json               # optional (write_timing_json=True)
   │   │   └── ga_go.db                  # or bh_go.db / simple_go.db
   │   ├── results_summary.json
   │   └── final_unique_minima/
   │       └── Pt5_minimum_01_<run_id>.xyz
   └── Pt5_ts_results/
       ├── run_20260703_130000_654321/
       │   ├── metadata.json
       │   ├── timing.json               # optional
       │   └── pair_0_1/
       │       └── neb_0_1_metadata.json
       ├── results_summary.json
       ├── ts_network_metadata.json
       └── final_unique_ts/
           ├── final_unique_ts_summary.json
           └── Pt5_ts_01.xyz

**Example:** ``run_go_campaign`` with ``output_dir="benchmark/results"``:

.. code-block:: text

   benchmark/results/
   ├── Pt4_searches/
   ├── Pt5_searches/
   └── Pt6_searches/

On-disk layout
--------------

Run IDs and resume semantics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each run creates a UTC microsecond directory ``run_YYYYMMDD_HHMMSS_ffffff``:

- ``run_go`` mints a fresh ``run_*`` per call; repeat calls merge prior minima
  via database discovery and deduplication.
- ``run_go_campaign`` shares one ``run_id`` across compositions (override via
  ``run_id=``).
- ``run_ts_search`` / ``run_go_ts`` mint a fresh ``run_*`` under
  ``{path_key}_ts_results/``. Re-running
  :func:`~scgo.ts_search.run_transition_state_search` with the same ``run_id``
  skips pairs whose ``neb_{pair_id}_metadata.json`` already has
  ``status="success"``.
- With ``clean=False`` (default), a run yielding zero valid minima preserves
  existing ``final_unique_minima/`` exports and prior DB tags. Passing
  ``clean=True`` prunes stale exports and clears prior ``final_unique_minimum``
  tags on matching-composition ``run_*`` DBs so downstream TS loaders stay in
  sync.
- :func:`~scgo.metadata.run_dir.get_run_directories` lists canonical datetime
  ``run_*`` directories only.

Per-run and campaign files
~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``run_*/metadata.json``: composition, params snapshot, ``path_key``, and
  provenance header (``schema_version=4``, ``scgo_version``, ``created_at``
  UTC ISO-8601 preserved across resumes, ``python_version``).
- ``run_*/ga_go.db`` (or ``bh_go.db`` / ``simple_go.db``): pure ASE SQLite DB
  plus an explicit ``scgo_metadata`` table (``created_by='scgo'``,
  ``schema_version=2``; see :mod:`scgo.metadata.db_stamp`).
- ``run_*/timing.json`` and campaign-root ``go_ts_timing.json``: optional
  wall-time reports when ``write_timing_json=True``
  (:mod:`scgo.utils.timing_report`).
- ``results_summary.json``, ``final_unique_minima/``, ``final_unique_ts/``,
  and ``ts_network_metadata.json``: campaign-level summaries, exports
  (:doc:`/uniqueness`), and minima connectivity graph.

NEB pair metadata
~~~~~~~~~~~~~~~~~

Each ``pair_<i>_<j>/neb_{i}_{j}_metadata.json`` records:

- **Energies & status:** ``status``, ``neb_converged``, ``ts_energy``,
  ``barrier_forward`` (``ts_energy - reactant_energy``), ``barrier_reverse``
  (``ts_energy - product_energy``), and ``barrier_height``
  (``ts_energy - min(reactant_energy, product_energy)``).
- **Path fidelity:** ``fidelity_single_step`` (contiguous bond-change window
  containing the energy max with no interior minimum) and
  ``fidelity_energy_at_bond_change`` (``None`` when endpoints share the same
  mobile bond set).
- **Vibrational verification:** ``saddle_verified``, ``n_imaginary_modes``,
  ``ts_imaginary_freq_cm``, and ``ts_mode_tangent_overlap`` (``|v_0 · τ_int|``).
- **Mechanism diagnostics** (``*_cluster_adsorbate``): ``ts_target_mode``,
  ``freeze_core_geometry``, ``ts_mechanism``, ``endpoint_core_rms``,
  ``endpoint_ads_hop``, ``ts_core_rms``, ``ts_mode_core_weight``, and
  ``ts_mode_adsorbate_weight``.

See :doc:`/ts_and_neb` for full semantics of vibrational verification and
mechanism classification.

.. _run-ids-and-provenance:

Provenance
~~~~~~~~~~

TS outputs (``results_summary.json``, NEB metadata, ``ts_network_metadata.json``)
record endpoint lineage in ``minima_provenance``:

- ``schema_version`` (``4``) / ``scgo_version`` / ``created_at`` /
  ``python_version``: shared output-JSON header (:mod:`scgo.metadata.provenance`).
- ``path_key`` and ``formula``: component-aware directory key and chemical
  formula (identical on slab-target types where ``composition=[]``).
- ``run_id``, ``source_db``, ``source_db_relpath``: originating GO run and DB
  (DBs outside a ``run_*`` directory are skipped).
- ``confid``, ``gaid``, ``systems_row_id``, ``unique_id``, ``final_id``,
  ``energy``: database row identifiers and endpoint energy (eV).

Reading results
---------------

Reload minima from completed searches without re-running GO:

.. code-block:: python

   from scgo import load_previous_run_results
   from scgo.database import load_reference_structures_cached

   minima = load_previous_run_results("Pt5_searches")
   refs = load_reference_structures_cached(
       "Pt5_searches", "**/*.db", composition=["Pt"] * 5
   )

Cached reads validate TTL plus a filesystem fingerprint covering each DB's
resolved path, ``(mtime_ns, size)``, and any companion ``-wal`` / ``-journal``
sidecars. See :doc:`/api/database` for low-level SQLite helpers and
:doc:`/api/runner_api` for runner return types.
