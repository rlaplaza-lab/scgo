Quick start
===========

Install the base package and run a first search with EMT, then adapt it for
MACE, a surface slab, adsorbates, transition states, or multi-composition
campaigns. Every ``run_*`` call requires ``system_type`` (see
:doc:`/system_types`).

.. _quickstart-try:

Try it
------

.. code-block:: bash

   pip install scgo

The base package (Python 3.12–3.14) runs all EMT examples below. MLIP backends
are optional extras (:doc:`/installation`).

.. code-block:: python

   from scgo import run_go
   from scgo.param_presets import get_testing_params

   results = run_go(
       ["Pt"] * 4,
       params=get_testing_params(),
       seed=42,
       system_type="gas_cluster",
   )

   for energy, atoms in results:
       print(f"{energy:.3f} eV  {atoms.get_chemical_formula()}")

``results`` is a list of ``(energy, Atoms)`` tuples sorted lowest energy first.
Compositions accept symbol lists (``["Pt"] * 4``) or formulas (``"Pt4"``).
:func:`~scgo.param_presets.get_testing_params` uses ASE's EMT calculator with a
tiny search budget (2 generations, population 5).

SCGO selects the optimizer from the moving-atom count: 1–2 gas atoms relax
directly, 3 bare atoms use basin hopping, and all other searches use a genetic
algorithm. Output goes to ``Pt4_searches/run_YYYYMMDD_HHMMSS_ffffff/`` with
deduplicated structures exported to ``Pt4_searches/final_unique_minima/`` (see
:doc:`/output_layout`).

.. _quickstart-mace:

A real potential
----------------

.. code-block:: bash

   pip install "scgo[mace]"

:func:`~scgo.param_presets.get_default_params` uses ``mace_matpes_0``
(MatPES r²SCAN + DFT-D3(BJ), downloaded on first run) and auto-selects
CUDA → Apple MPS → CPU. Without overrides, gas-phase ``Pt5`` auto-sizes to
population 83 and 65 generations (stopping after 10 stagnant generations; see
:doc:`/search_effort`). Remove the two override lines below for full auto sizing:

.. code-block:: python

   from scgo import run_go
   from scgo.param_presets import get_default_params

   params = get_default_params()
   params["optimizer_params"]["ga"]["niter"] = 2
   params["optimizer_params"]["ga"]["population_size"] = 5

   results = run_go(
       "Pt5",
       params=params,
       seed=42,
       system_type="gas_cluster",
   )

Set ``params["n_jobs"] = -2`` to parallelize CPU stages across all cores but
one. Other checkpoints, UMA/UPET setups, and dispersion options are in
:doc:`/parameters`.

.. _quickstart-surface:

On a surface
------------

Pass a ``surface_config`` and set ``system_type="surface_cluster"``.
:func:`~scgo.make_graphite_surface_config` builds an HOPG graphite slab named
``graphite``, writing to ``Pt5_graphite_searches/``:

.. code-block:: python

   from scgo import run_go, make_graphite_surface_config
   from scgo.param_presets import get_testing_params

   results = run_go(
       "Pt5",
       params=get_testing_params(),
       seed=42,
       surface_config=make_graphite_surface_config(),
       system_type="surface_cluster",
   )

Swap ``get_testing_params()`` for ``get_default_params()`` to run with MACE.
Graphene, vacancies, dopants, and custom slabs are covered in
:doc:`/surface_slab_guide`.

.. _quickstart-molecule:

With a molecule
---------------

Pass one ASE ``Atoms`` fragment (or a list of fragments) via ``adsorbates``
with ``system_type="gas_cluster_adsorbate"``:

.. code-block:: python

   from ase import Atoms
   from scgo import run_go
   from scgo.param_presets import get_testing_params

   oh = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.96]])

   results = run_go(
       "Pt5",
       params=get_testing_params(),
       seed=42,
       system_type="gas_cluster_adsorbate",
       adsorbates=oh,
   )

Output goes to ``Pt5_OH_searches/``. Add ``surface_config`` and set
``system_type="surface_cluster_adsorbate"`` to place the cluster and molecule
on a slab. Placement options live on
:class:`~scgo.cluster_adsorbate.config.ClusterAdsorbateConfig`
(:doc:`/api/cluster_adsorbate`).

.. _quickstart-slab:

The slab itself
---------------

``system_type="surface"`` optimizes the mobile top layers of a slab with no
nanoparticle core (pass ``[]`` for composition):

.. code-block:: python

   from scgo import run_go, make_defected_graphite_surface_config
   from scgo.param_presets import get_testing_params

   surface_config = make_defected_graphite_surface_config(
       n_vacancies=1,
       seed=42,
   )

   results = run_go(
       [],
       params=get_testing_params(),
       seed=42,
       surface_config=surface_config,
       system_type="surface",
   )

Output goes to ``defected_graphite_searches/`` (149-atom 5×5×3-layer slab).
Add ``adsorbates=oh`` and switch to ``system_type="surface_adsorbate"`` to
co-optimize the top layer and an adsorbate.

.. _quickstart-ts:

Transition states
-----------------

:func:`~scgo.runner_api.run_ts_search` loads minima from a prior GO run (``Pt4_searches/``
from the first example, or pass ``searches_dir``) and runs NEB on selected
endpoint pairs (see :doc:`/ts_and_neb`). For EMT, ``get_ts_search_params``
disables TorchSim automatically:

.. code-block:: python

   from scgo import run_ts_search
   from scgo.param_presets import get_ts_search_params

   ts_params = get_ts_search_params(
       calculator="EMT",
       system_type="gas_cluster",
       seed=42,
   )
   ts_params["max_pairs"] = 2

   results = run_ts_search(
       "Pt4",
       ts_params=ts_params,
       seed=42,
       system_type="gas_cluster",
   )

``results`` is a list of per-pair dicts; artifacts go to ``Pt4_ts_results/``.
To run GO and TS in a single call (writing under ``scgo_runs/Pt4_emt/`` by
default):

.. code-block:: python

   from scgo import run_go_ts
   from scgo.param_presets import get_testing_params, get_ts_search_params

   ts_params = get_ts_search_params(
       calculator="EMT",
       system_type="gas_cluster",
       seed=42,
   )
   ts_params["max_pairs"] = 2

   summary = run_go_ts(
       "Pt4",
       go_params=get_testing_params(),
       ts_params=ts_params,
       seed=42,
       system_type="gas_cluster",
   )

When ``seed`` is set in more than one place (call argument, ``go_params``,
``ts_params``), all values must agree.

.. _quickstart-campaign:

Several compositions
--------------------

Use :func:`~scgo.runner_api.build_one_element_compositions` or
:func:`~scgo.runner_api.build_two_element_compositions` with
:func:`~scgo.runner_api.run_go_campaign` (or ``run_ts_campaign`` / ``run_go_ts_campaign``):

.. code-block:: python

   from scgo import run_go_campaign
   from scgo.param_presets import get_testing_params
   from scgo.runner_api import build_one_element_compositions

   compositions = build_one_element_compositions("Pt", min_atoms=2, max_atoms=4)

   results = run_go_campaign(
       compositions,
       params=get_testing_params(),
       seed=42,
       system_type="gas_cluster",
   )

``results`` maps each composition's ``path_key`` (``"Pt2"``, ``"Pt3"``,
``"Pt4"``) to its ``(energy, Atoms)`` list. Failed compositions are logged as
empty lists without aborting the campaign.

Presets
-------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Preset
     - Use for
   * - ``get_testing_params()``
     - Fast EMT smoke run
   * - ``get_default_params()``
     - Production MACE GO defaults (MatPES r²SCAN + DFT-D3)
   * - ``get_torchsim_ga_params(...)``
     - Declarative TorchSim GA (MACE, UMA, or UPET)
   * - ``get_low_effort_torchsim_ga_params(...)``
     - ~25% budget MLIP GA for demos and CI
   * - ``get_ts_search_params(...)``
     - Production TS/NEB defaults for a ``system_type``

Full parameter tables are in :doc:`/parameters` and :doc:`/ts_and_neb`; preset
signatures live in :doc:`/api/param_presets`. Runnable scripts for all six
system types are in
`examples/ <https://github.com/rlaplaza-lab/scgo/blob/main/examples/README.md>`_.
