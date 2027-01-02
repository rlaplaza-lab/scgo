"""Local relaxation of a metal cluster with a small adsorbate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.optimize import LBFGS
from ase.optimize.optimize import Optimizer
from numpy.random import Generator

from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.constraints import (
    attach_core_fixatoms,
    attach_fix_bond_lengths,
    independent_distance_pairs_for_fragment,
)
from scgo.cluster_adsorbate.placement import place_fragment_on_cluster
from scgo.constants import DEFAULT_FMAX_THRESHOLD
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.metadata.provenance import output_json_provenance
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
    expand_cubic_cell_to_fit,
)
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    effective_pbc_mask,
    unwrap_connected_pbc,
)
from scgo.utils.rng_helpers import ensure_rng_or_create


def _validate_combined(
    combined: Atoms, config: ClusterAdsorbateConfig
) -> tuple[bool, str]:
    return validate_cluster_structure(
        combined,
        config.effective_min_distance_factor,
        config.structure_connectivity_factor,
        check_clashes=config.structure_check_clashes,
        check_connectivity=config.structure_check_connectivity,
        use_mic=atoms_has_periodic_cell(combined),
    )


def relax_metal_cluster_with_adsorbate(
    core: Atoms,
    calculator: Calculator,
    fragment_template: Atoms,
    rng: Generator | None = None,
    config: ClusterAdsorbateConfig | None = None,
    *,
    anchor_index: int = 0,
    bond_axis: tuple[int, int] | None = None,
    bond_pairs: Sequence[tuple[int, int]] = (),
    freeze_fragment_internal_geometry: bool = False,
    fix_core: bool = True,
    optimizer: type[Optimizer] = LBFGS,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    steps: int = 200,
    preplaced: Atoms | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """Place a rigid fragment (unless ``preplaced``), optionally relax with constraints.

    ``bond_pairs`` uses fragment-local indices; set
    ``freeze_fragment_internal_geometry=True`` to derive a full-rank internal
    distance basis automatically (matching the GA/BH path). Validates
    connectivity before and after relaxation when
    ``config.validate_combined_structure`` is True.
    """
    config = resolve_cluster_adsorbate_config(config)

    core_work = core.copy()
    n_core = len(core_work)
    n_frag = len(fragment_template)
    if n_frag == 0:
        raise SCGOValidationError("fragment_template must be non-empty")

    for i, j in bond_pairs:
        if not (0 <= i < n_frag and 0 <= j < n_frag):
            raise SCGOValidationError(
                f"Invalid fragment-local bond pair ({i}, {j}) "
                f"for fragment with {n_frag} atoms"
            )

    ref_syms = fragment_template.get_chemical_symbols()

    if preplaced is not None:
        if len(preplaced) != n_frag:
            raise SCGOValidationError(
                f"preplaced must have {n_frag} atoms like fragment_template, "
                f"got {len(preplaced)}"
            )
        if preplaced.get_chemical_symbols() != ref_syms:
            raise SCGOValidationError(
                "preplaced chemical symbols must match fragment_template: "
                f"{preplaced.get_chemical_symbols()!r} vs {ref_syms!r}"
            )
        frag = preplaced.copy()
    else:
        from scgo.cluster_adsorbate.sites import (
            slab_surface_layer,
            unwrap_core_for_hull_sites,
        )

        rng = ensure_rng_or_create(rng)
        eff_pbc = effective_pbc_mask(core_work.get_cell(), core_work.get_pbc())
        n_periodic_axes = int(np.count_nonzero(eff_pbc))
        is_slab_2d = n_periodic_axes == 2
        normal_axis = 2
        site_core_arg: Atoms | None = None
        clash_atoms_arg: Atoms | None = None
        if is_slab_2d:
            non_periodic = np.flatnonzero(~eff_pbc)
            if len(non_periodic) == 1:
                normal_axis = int(non_periodic[0])
            site_core_arg = slab_surface_layer(core_work, normal_axis)
        elif n_periodic_axes in (1, 3):
            unwrapped_core = unwrap_core_for_hull_sites(
                core_work,
                connectivity_factor=config.structure_connectivity_factor,
            )
            site_core_arg = unwrapped_core
            clash_atoms_arg = unwrapped_core
        frag = place_fragment_on_cluster(
            core_work,
            fragment_template,
            rng,
            config,
            anchor_index=anchor_index,
            bond_axis=bond_axis,
            site_core=site_core_arg,
            clash_atoms=clash_atoms_arg,
            uses_surface=is_slab_2d,
            surface_normal_axis=normal_axis,
        )
        if frag is None:
            raise SCGORuntimeError(
                "Adsorbate placement failed; increase max_placement_attempts "
                "or adjust height range"
            )

    combined = concatenate_inherit_cell_pbc(core_work, frag)
    # Only gas-phase (non-periodic) systems get a cubic bounding box; a periodic
    # core keeps its own cell/pbc.
    if not atoms_has_periodic_cell(combined):
        expand_cubic_cell_to_fit(combined, config.cell_margin)

    ok0: bool | None = None
    err0 = ""
    if config.validate_combined_structure:
        ok0, err0 = _validate_combined(combined, config)
        if not ok0:
            raise SCGOValidationError(
                "Combined core+adsorbate failed structure validation before relax: "
                + err0
            )

    if fix_core and n_core > 0:
        attach_core_fixatoms(combined, n_slab=0, n_core=n_core)
    if freeze_fragment_internal_geometry and not bond_pairs and n_frag >= 2:
        frag_pos = combined.get_positions()[n_core:]
        if atoms_has_periodic_cell(combined):
            frag_pos = unwrap_connected_pbc(
                frag_pos,
                np.asarray(combined.get_cell(), dtype=float),
                np.asarray(combined.get_pbc(), dtype=bool),
            )
        global_pairs = independent_distance_pairs_for_fragment(frag_pos, n_core)
        local_pairs = [(gi - n_core, gj - n_core) for gi, gj in global_pairs]
    else:
        local_pairs = [(int(i), int(j)) for i, j in bond_pairs]
        global_pairs = [(n_core + i, n_core + j) for i, j in local_pairs]
    if global_pairs:
        attach_fix_bond_lengths(combined, global_pairs)

    combined.calc = calculator
    e0 = float(combined.get_potential_energy())

    dyn = optimizer(combined, logfile=None)
    dyn.run(fmax=fmax, steps=steps)
    e1 = float(combined.get_potential_energy())

    ok1: bool | None = None
    err1 = ""
    if config.validate_combined_structure:
        ok1, err1 = _validate_combined(combined, config)
        if not ok1:
            raise SCGOValidationError(
                "Combined structure failed validation after relax: " + err1
            )

    use_mic = atoms_has_periodic_cell(combined)
    bond_lengths: dict[tuple[int, int], float] = {}
    for i, j in local_pairs:
        gi, gj = n_core + i, n_core + j
        key = (min(i, j), max(i, j))
        bond_lengths[key] = float(combined.get_distance(gi, gj, mic=use_mic))

    info: dict[str, Any] = {
        "initial_energy": e0,
        "final_energy": e1,
        "n_core": n_core,
        "n_frag": n_frag,
        "structure_ok_initial": ok0,
        "structure_error_initial": err0,
        "structure_ok_final": ok1,
        "structure_error_final": err1,
        "bond_lengths": bond_lengths,
    }
    calc_obj = combined.calc
    info.update(
        output_json_provenance(
            extra={
                "formula": combined.get_chemical_formula(),
                "n_core": n_core,
                "n_frag": n_frag,
                "calculator_class": (
                    calc_obj.__class__.__name__ if calc_obj is not None else None
                ),
                "placement": {
                    "anchor_index": anchor_index,
                    "bond_axis": list(bond_axis) if bond_axis is not None else None,
                    "preplaced": preplaced is not None,
                },
                "relax": {
                    "optimizer": optimizer.__name__,
                    "fmax": fmax,
                    "steps": steps,
                    "fix_core": fix_core,
                    "bond_pairs": [list(p) for p in bond_pairs],
                },
                "config": asdict(config),
            }
        )
    )
    return combined, info
