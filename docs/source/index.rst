SCGO Documentation
==================

.. raw:: html

   <div style="text-align: center; margin: 30px 0 20px 0;">
       <img src="_static/scgo_logo.svg" alt="SCGO" style="width: 200px;">
   </div>

**SCGO** searches for low-energy arrangements of atoms (metal clusters,
adsorbates, and reactive surface layers) using basin hopping or a genetic
algorithm, and locates transition states with nudged elastic band (NEB).
MACE, UMA, and UPET are optional extras running through ASE and TorchSim.

Start with :doc:`/installation` and run the first example in :doc:`/quickstart`.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart
   system_types

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   parameters
   ts_and_neb
   surface_slab_guide
   validation_and_constraints
   uniqueness
   output_layout
   search_effort
   benchmarks

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/runner_api
   api/param_presets
   api/scgo
   api/surface
   api/cluster_adsorbate
   api/symmetry
   api/ts_search
   api/validation_and_constraints_api
   api/algorithms
   api/calculators
   api/initialization
   api/database
   api/metadata
   api/system_types
   api/exceptions
   api/runners
   api/utils

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
