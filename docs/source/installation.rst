Installation
============

SCGO is on `PyPI <https://pypi.org/project/scgo/>`_. Python 3.12, 3.13, or 3.14.
SQLite needs the JSON1 extension (``pysqlite3-binary`` if your build lacks it).
The base install includes ``libmolsymm>=3.3.0`` for point-group search.

The EMT examples in :doc:`/quickstart` need only the base package. A
machine-learning potential needs exactly one extra. Do not mix ``[mace]``,
``[uma]``, and ``[upet]``. Missing or conflicting stacks raise
``SCGOConfigurationError``.

.. code-block:: bash

   pip install scgo                 # EMT tutorial
   pip install "scgo[mace]"         # or [uma] / [upet]

Current pins (see ``pyproject.toml``):

- ``[mace]``: ``mace-torch==0.3.17``, ``torch-sim-atomistic[mace]==0.7.0``,
  ``e3nn==0.4.4``, ``nvalchemi-toolkit-ops[torch]==0.4.1``, ``torch>=2.8.0,<2.16``,
  ``nvidia-nccl-cu12>=2.28`` (Linux only)
- ``[uma]``: ``fairchem-core>=2.27.0``, ``torch-sim-atomistic[fairchem]==0.7.0``
- ``[upet]``: ``upet>=0.3.1``, ``metatomic-ase>=0.1.4``,
  ``metatomic-torchsim>=0.1.7``, ``torch-sim-atomistic==0.7.0``

The MACE default is MatPES r²SCAN plus DFT-D3(BJ)
(``dispersion_xc="r2scan"``). See :doc:`/parameters`.

With ``device`` unset, MACE uses CUDA, then Apple MPS, then CPU. UMA and UPET
use CUDA, then CPU. An unsupported ``device`` string raises
``SCGOValidationError``.

Every ``run_*`` entry point calls :func:`~scgo.configure`, which sets
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` unless that variable is
already set or ``SCGO_SKIP_PYTORCH_CONFIG`` is set.

From source
-----------

.. code-block:: bash

   git clone https://github.com/rlaplaza-lab/scgo.git
   cd scgo
   conda env create -f environment.yml        # creates 'scgo' with [mace,dev]
   conda activate scgo
   pip install -r docs/source/requirements.txt  # optional: Sphinx docs
   pre-commit install

``environment.yml`` installs the MACE stack. Create or reinstall separate
environments for UMA and UPET (or refresh an existing editable checkout):

.. code-block:: bash

   # MACE + dev (existing 'scgo' env)
   conda activate scgo && pip install -e ".[mace,dev]"

   # UMA + dev
   conda create -n scgo-uma python=3.13 sqlite pip -c conda-forge -y
   conda activate scgo-uma && pip install -e ".[uma,dev]"

   # UPET + dev
   conda create -n scgo-upet python=3.13 sqlite pip -c conda-forge -y
   conda activate scgo-upet && pip install -e ".[upet,dev]"

Parallel jobs and HPC
---------------------

Run folders are unique (``run_YYYYMMDD_HHMMSS_ffffff``), so parallel jobs under
the same parent usually write different ``*.db`` files. Prefer one output
directory (or scratch) per job when sharing a filesystem.

SQLite defaults to WAL off (fewer ``-wal``/``-shm`` issues on Lustre/GPFS/NFS).
Database discovery always merges the in-process registry with a ``run_*/``
filesystem scan so databases written on disk outside the current registry are
never missed.

Set ``SCGO_LOCAL_DEV=1`` or ``configure_logging(..., hpc_mode=False)`` for
noisier local logs.

**Parallelism:** SCGO defaults to a single worker so it does not oversubscribe
the host alongside internal BLAS / MACE / TorchSIM thread pools. A single
top-level knob, ``n_jobs`` in ``go_params``, scales every CPU-bound stage at
once (GA population initialization, GA offspring construction, post-GO
validation):

- ``1`` (default): sequential
- ``-1``: use every process-available CPU (respects CPU affinity, cgroup, and SLURM allocation limits)
- ``-2``: use every process-available CPU except one (respects CPU affinity, cgroup, and SLURM allocation limits; good default on shared nodes)
- ``N``: cap to ``N`` workers

Per-stage keys (``optimizer_params["ga"]["n_jobs_population_init"]``,
``optimizer_params["ga"]["n_jobs_offspring"]``, and ``validation_n_jobs``)
override the top-level knob; ``None`` inherits it.

.. code-block:: python

   from scgo import run_go
   from scgo.param_presets import get_default_params

   params = get_default_params()
   params["n_jobs"] = -2  # all CPUs but one, across every parallel stage

   results = run_go("Pt5", params=params, seed=42, system_type="gas_cluster")
