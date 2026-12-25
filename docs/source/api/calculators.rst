Calculators
===========

Energy-calculator interfaces and batch relaxers. See :mod:`scgo.calculators`
for the lazy-imported MACE / UMA / UPET / TorchSim symbols.

.. automodule:: scgo.calculators
   :members:
   :undoc-members:
   :show-inheritance:

ASE batch relaxer
-----------------

.. automodule:: scgo.calculators.ase_batch_relaxer
   :members:
   :undoc-members:
   :show-inheritance:

TorchSim helpers
----------------

.. automodule:: scgo.calculators.torchsim_helpers
   :members: TorchSimBatchRelaxer, build_torchsim_relaxer, build_torchsim_fixatoms_from_ase_batch, collect_ase_fixatoms_indices
   :undoc-members:

.. autoclass:: scgo.calculators.torchsim_neb.NebBandRelaxOutput
   :members:
   :undoc-members:

TorchSim constraints
--------------------

.. automodule:: scgo.calculators.torchsim_constraints
   :members: TorchSimFixBondLengths, TorchSimPointGroupProjection, build_torchsim_fixbondlengths_from_ase_batch, build_torchsim_point_group_from_ase_batch, collect_ase_fixbondlengths
   :undoc-members:

DFT-D3(BJ) dispersion
---------------------

.. automodule:: scgo.calculators.dispersion
   :no-members:

.. autodata:: scgo.calculators.dispersion.MATPES_R2SCAN_MODEL
.. autodata:: scgo.calculators.dispersion.R2SCAN_DISPERSION_XC
.. autofunction:: scgo.calculators.dispersion.resolve_mace_dispersion_xc
.. autofunction:: scgo.calculators.dispersion.clear_d3_parameter_cache
.. autofunction:: scgo.calculators.dispersion.make_r2scan_d3_model
.. autofunction:: scgo.calculators.dispersion.wrap_model_with_r2scan_d3
.. autofunction:: scgo.calculators.dispersion.r2scan_d3_energy_forces
.. autofunction:: scgo.calculators.dispersion.r2scan_d3_hessian
