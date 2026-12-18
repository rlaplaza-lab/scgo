# SCGO Examples

Most scripts are `run_go_ts` smoke runs for the supported system types
(MACE + TorchSim). Each builds params from `get_low_effort_torchsim_ga_params` /
`get_low_effort_ts_search_params` for its `system_type`, overriding only
`max_pairs` (the NEB budget) plus a few example-specific knobs. Those presets
are reduced-budget (~25% of production) variants of `get_torchsim_ga_params` /
`get_ts_search_params`: calculator, TorchSim relaxer and NEB physics knobs are
inherited unchanged; only GA and NEB step budgets shrink (floored so bands still
converge). The Kaggle GPU matrix in
`tests/integration/test_gpu_examples_integration.py` builds its params from the
same two presets, so CI cannot drift from these scripts. For a full-strength
campaign, swap in the production presets.

The bond cutoff defaults to `1.25` times the covalent sum (`CONNECTIVITY_FACTOR=1.25`, used by bare gas `example_pt5_gas.py`). All surface and adsorbate examples set `connectivity_factor=1.8`, and adsorbate examples also set `freeze_adsorbate_internal_geometry=True`. Adsorbate examples often use
fewer `max_pairs` because IDPP screening is heavier and their bands resolve
covalent-radii-scaled `"auto"` image counts, spring constants, and endpoint-mismatch gates.

| Script | System type | `max_pairs` | `neb_steps` | TS preset highlights |
|--------|-------------|-------------|-------------|----------------------|
| `example_pt5_gas.py` | `gas_cluster` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, `"auto"` images & spring constant, parallel NEB |
| `example_pt5_oh_gas.py` | `gas_cluster_adsorbate` | 6 | `"auto"` | climb, shared `neb_fmax=0.05`, `"auto"` images & `max_endpoint_mismatch="auto"`, parallel NEB |
| `example_pt5_graphite.py` | `surface_cluster` | 24 | 2000 | climb, production `neb_steps` (example override), shared `neb_fmax=0.05`, MIC + cell remap, no lattice rotation, parallel NEB |
| `example_pt5_2oh_graphite.py` | `surface_cluster_adsorbate` | 8 | `"auto"` | climb, shared `neb_fmax=0.05`, parallel NEB, no lattice rotation, `max_endpoint_mismatch="auto"` |
| `example_defected_graphite.py` | `surface` | 16 | `"auto"` | climb, top-layer slab search on vacancy-defected graphite |
| `example_n_doped_graphite.py` | `surface_adsorbate` | 4 | `"auto"` | top-layer + OH on N-doped graphite |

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
