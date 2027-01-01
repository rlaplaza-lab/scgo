How automatic searches are sized
================================

When ``population_size``, ``niter``, or basin-hopping hops are left on
``"auto"``, SCGO sizes the search from an estimate of distinct atomic
arrangements (lattice animals, growing as :math:`\mu^N` modulo rotations),
tempered by a shared exponent :math:`\alpha = 0.03` and bounded to
``[3, 1000]``.

Example auto budgets
--------------------

.. list-table::
   :widths: 36 32 32
   :header-rows: 1

   * - System
     - GA ``(population_size, niter)``
     - Notes
   * - ``Pt5`` (vacuum)
     - ``(83, 65)``
     - Small cluster; stays near the atom-count floor
   * - ``Pt10`` (vacuum)
     - ``(86, 86)``
     - GA anchor cluster (:math:`M(10) = 86`)
   * - ``Pt10`` (surface)
     - ``(91, 86)``
     - Reduced rotational symmetry widens population
   * - ``Pt5Co5`` (vacuum)
     - ``(102, 86)``
     - Chemical mixing widens population; generations unchanged
   * - ``Pt38`` (vacuum)
     - ``(336, 131)``
     - Extra slots widen population first
   * - ``Pt55`` (vacuum / surface)
     - ``(908, 143)`` / ``(958, 143)``
     - Approaching the 1000 population cap
   * - ``Pt3`` (vacuum, BH)
     - ``51`` hops
     - BH anchor (:math:`M(3) = 51`)

What drives the budget
----------------------

- **Cluster size & alloying:** More core atoms and multiple elements multiply
  arrangements, widening ``population_size`` while ``niter`` stays on the
  moving-atom curve until the population hits 1000.
- **Support symmetry:** A supported cluster can only rotate in-plane
  (:math:`|G| = 4` vs. :math:`24` in vacuum), widening population slightly by
  :math:`6^{\alpha}`. Frozen slab atoms are not counted.
- **Adsorbates:** Mobile molecule atoms raise the moving-atom floor
  :math:`N_{\mathrm{mobile}}`, and multi-fragment placement adds a site term
  :math:`\Omega_{\mathrm{sites}}`.
- **Bare slabs:** Searches with no core atoms use :math:`N_{\mathrm{mobile}}`
  for the floor :math:`M` and add :math:`\Omega_{\mathrm{sites}}` only when
  adsorbates are present.

Equations
---------

Natural logarithms throughout. For a core of :math:`N` atoms with element
counts :math:`n_1,\ldots,n_M`,

.. math::

   \log \Omega = N \log \mu - \log \lvert G \rvert
   + \log \frac{N!}{n_1! \cdots n_M!}
   + \log \Omega_{\mathrm{sites}},

with cubic site-animal growth constant :math:`\mu = 8.35` (series estimate
8.347), :math:`\lvert G \rvert = 24` in vacuum and :math:`4` on a surface
(hexagonal 6-fold symmetry changes slot counts by ~1%, so all surfaces share 4;
including reflections leaves the ratio unchanged). For :math:`k` adsorbate
fragments with :math:`f_i` identical copies of each kind,

.. math::

   \log \Omega_{\mathrm{sites}}
   = \log \frac{n_{\mathrm{sites}}!}{(n_{\mathrm{sites}} - k)! \, f_1! \cdots f_m!},

where :math:`n_{\mathrm{sites}} = \max(k, \mathrm{round}(N^{2/3}))` for
clusters/islands, or the number of mobile slab atoms on a bare slab.

Let :math:`N_{\mathrm{mobile}} \ge 1` be the moving-atom count. The
atom-count floor is

.. math::

   M = \min\bigl(1000,\, \max\bigl(3,\,
   \lfloor 3 + 35 \ln(1 + N_{\mathrm{mobile}}) \rfloor\bigr)\bigr).

**Genetic algorithm:** Anchored at a unary 10-atom vacuum cluster
(:math:`E_{\mathrm{ref}} = M(10)^2 = 86^2`) with :math:`\alpha = 0.03`:

.. math::

   \log E = \log E_{\mathrm{ref}}
   + \alpha \, (\log \Omega - \log \Omega_{\mathrm{ref}}),

.. math::

   (P, G) =
   \begin{cases}
   (M, M) & \text{if } E \le M^{2}, \\
   \bigl(\min(1000, \lceil E/M \rceil),\; M\bigr)
     & \text{if that product covers } E, \\
   \bigl(1000,\; \min(1000, \lceil E/1000 \rceil)\bigr)
     & \text{otherwise.}
   \end{cases}

For a bare slab (no core), :math:`E = M^2 \Omega_{\mathrm{sites}}^{\alpha}`.

**Basin hopping:** Anchored at a unary vacuum trimer (:math:`M(3) = 51`),

.. math::

   E_{\mathrm{BH}} = 51 \, (\Omega / \Omega_3)^{\alpha}, \qquad
   \mathrm{hops} = \min\bigl(1000,\, \max(M, \lceil E_{\mathrm{BH}} \rceil)\bigr),

or :math:`\min(1000, \lceil M \,\Omega_{\mathrm{sites}}^{\alpha} \rceil)` on a
bare slab.

Single-optimization step budgets
--------------------------------

Per-structure relaxation and NEB step budgets use separate curves rather than
:math:`M`:

- ``niter_local_relaxation="auto"`` scales with mobile degrees of freedom and
  ``fmax``: on bare ``gas_cluster`` at ``fmax=0.05`` eV/Å it equals
  ``clip(floor(50 + 50 * ln(1 + N_mobile)), 50, 2000)``; tighter ``fmax``
  multiplies by ``1 + 0.35 * max(0, ln(0.05 / fmax))``; adsorbate and slab
  interfaces add soft-DOF terms, and surface presets floor the budget at
  ``400 * tol_factor`` steps (explicit integers below ``400`` warn).
- ``neb_steps="auto"`` scales with :math:`N_{\mathrm{mobile}}` (never frozen
  slab atoms), image count, and ``neb_fmax`` via
  :func:`~scgo.ts_search.neb_interpolation.resolve_neb_band_params`, floored at
  ``800`` (bare gas), ``1400`` (bare surface), and ``2500`` (adsorbate).

Calibration of :math:`\alpha`
-----------------------------

:math:`\alpha = 0.03` is a shared slope fitted jointly to local MACE first-hit
waits on Pt4–Pt11 (geometric mean over three seeds) and published Lennard-Jones
basin-hopping waits at 38, 75, and 102 atoms (raw slope ``0.037 ± 0.019``,
rounded to two digits). Neither benchmark dataset ships with the package.
