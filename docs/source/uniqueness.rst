Uniqueness (de-duplication)
===========================

Global optimization discovers the same isomer repeatedly. SCGO treats two
structures as duplicates only when **both** energy and geometry match:

1. **Energy:** energies differ by at most ``energy_tolerance`` (default
   ``"auto"``, coupled to ``(fmax, N_mobile)`` within ``[0.015, 0.12]`` eV;
   explicit floats override).
2. **Geometry:** sorted interatomic distances of the **moving** atoms agree
   within ``comparator_tol`` (cumulative, default ``0.05``) and
   ``comparator_pair_cor_max`` (single-pair max, default ``"auto"``:
   ``~0.257 * d_cov`` generally, or ``~0.165 * d_cov`` on supported clusters).

A higher-energy copy of a known isomer is dropped; two distinct shapes at nearly
identical energy are both kept. The geometry metric follows Vilhelmsen and
Hammer, *Phys. Rev. Lett.* **108**, 126101 (2012) (pairwise checks divide by
the smaller distance sum; batch ``DiversityScorer`` normalizes by each
reference's distance sum).

What is compared
----------------

.. list-table::
   :widths: 38 62
   :header-rows: 1

   * - System type
     - Atoms compared
   * - ``gas_cluster`` / ``gas_cluster_adsorbate``
     - Full cluster (including adsorbates)
   * - ``surface_cluster`` / ``surface_cluster_adsorbate``
     - Deposit and adsorbates at weight ``1.0``, plus support at weight ``0.2``
       (mobile layers, or the top two crystallographic layers if the slab is
       fully frozen so the adsorption site still counts)
   * - ``surface`` / ``surface_adsorbate``
     - Mobile top slab layers (and adsorbates); frozen bottom layers ignored

On periodic slabs, distances wrap by minimum-image convention (MIC) so a shift
by a lattice vector still matches. Gas clusters never wrap.

Role blocks and weighting
~~~~~~~~~~~~~~~~~~~~~~~~~

Moving atoms are split into **role blocks**—``mobile_slab``, ``deposit``,
``adsorbate``—and each block's distances are normalized internally before
combining. Cross-block distances are also compared (weight
``comparator_cross_weight=1.0``), distinguishing adsorbate binding sites (fcc
vs. hcp vs. bridge) and cluster–support registry even on same-element supports.
Set a block weight to ``0.0`` (e.g. ``{"mobile_slab": 0.0}``) to exclude it.

Because block normalization keeps deposit differences undiluted,
``surface_cluster`` and ``surface_cluster_adsorbate`` use the tighter default
``comparator_pair_cor_max="auto"`` ≈ ``0.165 * d_cov`` (``0.45`` Å at Pt
``2.72`` Å bond diameter, vs. ``0.70`` Å generally).

When uniqueness runs
--------------------

- **Genetic algorithm:** continuously during search (rediscovered isomers also
  accrue a fitness penalty via a rediscovery counter).
- **Basin hopping:** at end of run unless ``deduplicate=False``.
- **Campaign finalize:** at the end of every run (including ``simple_go``)
  before connectivity/Hessian validation and export to
  ``final_unique_minima/`` (:doc:`/output_layout`).

Rejecting identical **starting guesses** is a separate geometric check and does
not use this energy-and-shape comparator.

Knobs
-----

Set these under ``optimizer_params["ga"]``, ``"bh"``, or ``"simple"``
(block-weighting knobs apply to ``ga`` and ``bh``):

.. list-table::
   :widths: 34 18 48
   :header-rows: 1

   * - Knob
     - Default
     - Meaning
   * - ``energy_tolerance``
     - ``"auto"``
     - Max energy difference (eV) to consider two structures duplicates
   * - ``comparator_pair_cor_max``
     - ``"auto"``
     - Max single interatomic-distance difference (``~0.257 * d_cov``, or
       ``~0.165 * d_cov`` on supported clusters)
   * - ``comparator_tol``
     - ``0.05``
     - Cumulative normalized shape mismatch tolerance
   * - ``comparator_n_top``
     - ``None``
     - Leave ``None`` for role-block comparison; set an integer to force the
       legacy single-window tail comparison
   * - ``comparator_component_weights``
     - ``None`` (type-aware)
     - Per-role weights, e.g. ``{"mobile_slab": 0.2}``; ``0`` excludes a block
   * - ``comparator_cross_weight``
     - ``1.0``
     - Weight on cross-block (binding-geometry) distance terms
   * - ``deduplicate`` (BH only)
     - ``True``
     - End-of-run BH filter (the campaign pass still runs if ``False``)

Smaller values keep more isomers; larger values collapse more near-copies:

.. code-block:: python

   from scgo.param_presets import get_default_params

   params = get_default_params()
   params["optimizer_params"]["ga"]["energy_tolerance"] = 0.01
   params["optimizer_params"]["ga"]["comparator_pair_cor_max"] = 0.4

.. caution::

   Setting ``comparator_use_mic=False`` on ``SurfaceSystemConfig`` affects
   **GO uniqueness only**. Transition-state dedupe, pair selection, and NEB
   interpolation always force MIC on surface types via
   :func:`~scgo.system_types.uses_surface` and log a warning when the knob
   disagrees.

Transition states
-----------------

TS search reuses the same role-block energy-and-shape comparator:

- **Input minima** are filtered with the GO rule
  (``minima_energy_tolerance`` + GO geometry cutoffs).
- **Converged saddles** are filtered into ``final_unique_ts/`` using
  ``ts_energy_tolerance``, ``similarity_tolerance`` (``0.05``), and the tighter
  ``similarity_pair_cor_max="auto"`` (``~0.0368 * d_cov``, ``0.1`` Å at Pt
  scale).

See :doc:`/ts_and_neb` for pair selection and saddle verification.
