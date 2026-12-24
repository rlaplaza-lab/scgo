Benchmarks
==========

SCGO ships **long-running MLIP regression scripts** under ``benchmark/`` at the
repository root, separate from the fast unit tests of the benchmark helpers in
``tests/benchmark/``.

Dependencies
------------

- **MACE (default):** ``pip install -e ".[mace]"`` (TorchSim GA + MACE)
- **UMA:** separate env; ``--backend uma``
- **UPET:** separate env with ``scgo[upet]``

Output layout
-------------

All scripts write under ``benchmark/results/``. See :doc:`/output_layout` for the
complete directory structure. TS runs add sibling ``{path_key}_ts_results/`` trees
with the same run-oriented layout (``run_*/``, summaries, deduplicated exports);
pair work lives under ``pair_*`` subdirs.

Benchmark CLI scripts explicitly enable ``write_timing_json`` and ``detailed_timing``
on their preset dicts so CLI profiling lines match ``{run_dir}/timing.json`` on disk.

Entry points
------------

Run directly as standalone scripts or as modules:

.. code-block:: bash

   python benchmark/benchmark_Pt.py --help
   python benchmark/benchmark_Pt_surface_graphite.py --help
   python benchmark/benchmark_parallel_neb.py --help
   python -m benchmark.benchmark_Pt --help

Shared CLI flags (see ``benchmark.benchmark_common.add_common_benchmark_cli``):

- ``--backend {mace,uma,upet}``: default from ``SCGO_BENCHMARK_BACKEND`` (``mace``)
- ``--model-name``, ``--seed``, ``--uma-task``, ``--upet-version``,
  ``--clusters``, ``--niter``, ``--population-size``

``benchmark_Pt_surface_graphite.py`` additionally accepts ``--slab-layers``,
``--slab-repeat-xy``, and ``--batch-size`` (default ``None``, enabling TorchSim
VRAM autobatching). ``benchmark_parallel_neb.py`` uses the default MACE
TorchSim TS preset (MACE-only).

Pytest
------

``pytest.ini`` sets ``testpaths = tests``, so ``benchmark/`` is out of scope
for the default run. ``benchmark_Pt.py`` is marked ``slow`` and
``requires_cuda``. To run that hook explicitly:

.. code-block:: bash

   pytest benchmark/ -m "slow and requires_cuda"

See also `benchmark/README.md <https://github.com/rlaplaza-lab/scgo/blob/main/benchmark/README.md>`_
in the repository for maintainer notes.
