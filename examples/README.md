# SCGO Examples

Most scripts are `run_go_ts` smoke runs for the supported system types
(MACE + TorchSim). Each builds params directly from
`get_low_effort_torchsim_ga_params` / `get_low_effort_ts_search_params` for its
`system_type`. Those presets are reduced-budget (~25% of production GA, default
`max_pairs=6` for TS) variants of `get_torchsim_ga_params` /
`get_ts_search_params`: calculator, TorchSim relaxer, and NEB convergence
physics (`neb_steps="auto"`, `neb_n_images="auto"`, `neb_spring_constant="auto"`,
`neb_fmax=0.05`, climb) are inherited unchanged so every band converges to
production standards. The GPU integration matrix in
`tests/integration/test_gpu_examples_integration.py` builds its params from the
same presets (with T4-budgeted per-case `max_pairs`). For a full-strength
campaign, swap in the production presets.

All examples run at the default covalent connectivity threshold
(`CONNECTIVITY_FACTOR=1.2`); graphite interlayer and adsorbate/cluster–graphite
contacts use species-aware Alvarez van der Waals stacking cutoffs automatically.
Adsorbate examples also opt into `freeze_adsorbate_internal_geometry=True` to
keep adsorbate fragments rigid.

| Script | System type | `max_pairs` | `neb_steps` | TS preset highlights |
|--------|-------------|-------------|-------------|----------------------|
| `example_pt5_gas.py` | `gas_cluster` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, `"auto"` images & spring constant, parallel NEB |
| `example_pt5_oh_gas.py` | `gas_cluster_adsorbate` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, `"auto"` images & `max_endpoint_mismatch="auto"`, parallel NEB |
| `example_pt5_graphite.py` | `surface_cluster` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, MIC + cell remap, 12 eV spurious-barrier screen, parallel NEB |
| `example_pt5_2oh_graphite.py` | `surface_cluster_adsorbate` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, MIC + cell remap, `max_endpoint_mismatch="auto"`, parallel NEB |
| `example_defected_graphite.py` | `surface` | 6 | `"auto"` | climb, top-layer slab search on vacancy-defected graphite, 12 eV spurious-barrier screen, parallel NEB |
| `example_n_doped_graphite.py` | `surface_adsorbate` | 6 | `"auto"` | climb, top-layer + OH on N-doped graphite, parallel NEB |

GO-only:

| Script | System type | Notes |
|--------|-------------|-------|
| `example_pt5_orr_defected_graphite.py` | `surface_cluster` then `surface_cluster_adsorbate` | Four `run_go` searches: bare Pt5, then Pt5+O, Pt5+OH, Pt5+OOH on monovacancy graphite |

All graphite scripts build slabs via the HOPG 5×5 × 3-layer preset helpers
(`make_hopg_5x5_graphite_surface_config`,
`make_hopg_5x5_defected_graphite_surface_config`, or
`make_n_doped_graphite_surface_config` for N-doping). Slab geometry is not
hard-coded in the examples; only defect/dopant counts differ where noted
(`n_dopants=2` in the N-doped example).

```bash
pip install -e ".[mace]"
python examples/example_pt5_gas.py
python examples/example_pt5_oh_gas.py
python examples/example_pt5_graphite.py
python examples/example_pt5_2oh_graphite.py
python examples/example_defected_graphite.py
python examples/example_n_doped_graphite.py
python examples/example_pt5_orr_defected_graphite.py
```

Each run creates a new datetime `run_*` under `examples/results/{stem}_mace/`
(`{path_key}_searches/` and, for GO+TS, `{path_key}_ts_results/`; timing JSON
enabled). Path keys are component-aware, for example `Pt5`, `Pt5_OH`,
`Pt5_graphite`, `Pt5_OH_OH_graphite`, `defected_graphite`,
`OH_n_doped_graphite`. Reusing the same `output_stem` can seed GO from prior
DBs in that tree; use a fresh stem (or delete the old tree) for a clean
end-to-end check. Override the stem without editing the script via
`SCGO_EXAMPLE_OUTPUT_STEM=my_fresh_stem`. See
[`docs/source/output_layout.rst`](../docs/source/output_layout.rst)
(*On-disk layout*).
