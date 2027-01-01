Installation
============

SCGO is on `PyPI <https://pypi.org/project/scgo/>`_ for Python 3.12, 3.13, and
3.14. SQLite requires the JSON1 extension (install ``pysqlite3-binary`` if your
Python build lacks it). The base install includes ``libmolsymm>=3.3.0`` for
point-group search.

The EMT examples in :doc:`/quickstart` need only the base package. For a
machine-learning potential, install **exactly one** extra—do not mix
``[mace]``, ``[uma]``, and ``[upet]`` in the same environment (missing or
conflicting stacks raise ``SCGOConfigurationError``):

.. code-block:: bash

   pip install scgo                 # base package (EMT tutorial)
   pip install "scgo[mace]"         # or [uma] / [upet]

Current MLIP stack pins (from ``pyproject.toml``):

- ``[mace]``: ``mace-torch==0.3.17``, ``torch-sim-atomistic[mace]==0.7.0``,
  ``e3nn==0.4.4``, ``nvalchemi-toolkit-ops[torch]==0.4.1``, ``torch>=2.8.0,<2.16``,
  ``nvidia-nccl-cu12>=2.28`` (Linux only)
- ``[uma]``: ``fairchem-core>=2.27.0``, ``torch-sim-atomistic[fairchem]==0.7.0``
- ``[upet]``: ``upet>=0.3.1``, ``metatomic-ase>=0.1.4``,
  ``metatomic-torchsim>=0.1.7``, ``torch-sim-atomistic==0.7.0``

The default MACE preset is MatPES r²SCAN with DFT-D3(BJ)
(``dispersion_xc="r2scan"``; see :doc:`/parameters`). When ``device`` is unset,
MACE picks CUDA → Apple MPS → CPU; UMA and UPET pick CUDA → CPU. Unsupported
``device`` strings raise ``SCGOValidationError``.

Every ``run_*`` entry point calls :func:`~scgo.configure`, which sets
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` unless already set or
``SCGO_SKIP_PYTORCH_CONFIG`` is defined.

From source
-----------

.. code-block:: bash

   git clone https://github.com/rlaplaza-lab/scgo.git
   cd scgo
   conda env create -f environment.yml        # creates 'scgo' with [mace,dev]
   conda activate scgo
   pip install -r docs/source/requirements.txt  # optional: Sphinx docs
   pre-commit install

Use separate conda environments when developing against UMA or UPET:

.. code-block:: bash

   conda create -n scgo-uma  python=3.13 sqlite pip -c conda-forge -y
   conda activate scgo-uma  && pip install -e ".[uma,dev]"

   conda create -n scgo-upet python=3.13 sqlite pip -c conda-forge -y
   conda activate scgo-upet && pip install -e ".[upet,dev]"

Parallel jobs and HPC
---------------------

- **Shared filesystems:** Each run writes to a unique timestamp directory
  (``run_YYYYMMDD_HHMMSS_ffffff``) with SQLite WAL off by default to avoid
  ``-wal``/``-shm`` lock issues on Lustre/GPFS/NFS. Still prefer one output
  directory (or node-local scratch) per job.
- **Database discovery:** Always merges the in-process registry with a
  ``run_*/`` filesystem scan so databases written outside the current process
  are never missed.
- **Logging:** Set ``SCGO_LOCAL_DEV=1`` or ``configure_logging(..., hpc_mode=False)``
  for noisier local logs.
- **CPU parallelism:** SCGO defaults to ``n_jobs=1`` to avoid oversubscribing
  BLAS / MACE / TorchSim threads. Set ``params["n_jobs"]`` to ``-2`` (all
  available CPUs except one, honoring CPU affinity, cgroups, and SLURM
  allocations), ``-1`` (all available CPUs), or a positive integer ``N`` to
  scale GA initialization, offspring generation, and validation together.
  Per-stage overrides live in :doc:`/parameters`.
