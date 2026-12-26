"""Shared Pt3+OH parent builders for GA acceptance tests."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.algorithms.partition_metadata import apply_mobile_core_ads_tags
from scgo.cluster_adsorbate.hierarchical import build_hierarchical_core_fragment_cluster
from scgo.initialization.atomic_radii import build_blmin, build_blmin_from_zs
from scgo.surface.deposition import create_deposited_cluster
from scgo.system_types import AdsorbateDefinition, StructureValidationPolicy
from tests.helpers import blmin_for_atoms, make_pt111_surface_config
from tests.helpers import oh_template as _oh_template


def make_gas_offspring_context(
    composition: list[str] | None = None,
    *,
    positions: list[list[float]] | None = None,
    cell: list[float] | None = None,
    rng: np.random.Generator | None = None,
    use_adaptive: bool = False,
    current_mutation_probability: float = 0.0,
    operators_epoch: int = 0,
    fast_prefilter_enabled: bool = False,
    attach_emt: bool = False,
):
    """Build a standard gas-phase ``OffspringBuildContext`` for worker/pickle tests."""
    from ase.calculators.emt import EMT

    from scgo.algorithms.ga_operators import create_mutation_operators
    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        OffspringBuildContext,
        _picklable_atoms_copy,
    )
    from scgo.utils.mutation_weights import get_adaptive_mutation_config

    comp = list(composition) if composition is not None else ["Pt", "Pt", "Pt"]
    pos = (
        positions
        if positions is not None
        else [[i * 2.5, 0.0, 0.0] for i in range(len(comp))]
    )
    atoms_template = Atoms(
        symbols=comp,
        positions=pos,
        cell=cell if cell is not None else [20.0, 20.0, 20.0],
        pbc=False,
    )
    if attach_emt:
        atoms_template.calc = EMT()
    blmin = blmin_for_atoms(atoms_template)
    operators_list, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=len(comp),
        blmin=blmin,
        rng=rng if rng is not None else np.random.default_rng(0),
    )
    adaptive_config = get_adaptive_mutation_config(
        composition=comp,
        current_generation=0,
        total_generations=1,
        use_adaptive=use_adaptive,
        generations_without_improvement=0,
    )
    ctx = OffspringBuildContext(
        atoms_template=_picklable_atoms_copy(atoms_template),
        n_to_optimize=len(comp),
        composition=comp,
        blmin=blmin,
        system_type="gas_cluster",
        n_slab=0,
        n_frozen_prefix=0,
        use_mic=False,
        slab_for_pairing=None,
        surface_normal_axis=2,
        adsorbate_definition=None,
        validation=StructureValidationPolicy(),
        freeze_adsorbate_internal_geometry=False,
        adsorbate_fragment_templates=None,
        surface_config=None,
        adaptive_config=adaptive_config,
        current_mutation_probability=current_mutation_probability,
        operators_list=operators_list,
        name_map=name_map,
        operators_epoch=operators_epoch,
        fast_prefilter_enabled=fast_prefilter_enabled,
    )
    return ctx, atoms_template, adaptive_config


def _oh_adsorbate_definition(n_oh: int) -> AdsorbateDefinition:
    ads_symbols = ["O", "H"] * n_oh
    return AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=ads_symbols,
        adsorbate_fragment_lengths=[2] * n_oh,
        fragment_bond_axis=[0, 1],
    )


def _gas_pt3_oh_parent(
    *, seed: int = 101, n_oh: int = 1
) -> tuple[Atoms, list[str], dict, AdsorbateDefinition]:
    ads = _oh_adsorbate_definition(n_oh)
    templates = [_oh_template() for _ in range(n_oh)]
    built = build_hierarchical_core_fragment_cluster(
        ads,
        np.random.default_rng(seed),
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
        fragment_templates=templates,
        cluster_adsorbate_config=None,
        max_placement_attempts=200 if n_oh == 1 else 500,
    )
    assert built is not None
    parent = built.copy()
    parent.set_cell([20, 20, 20])
    parent.set_pbc(False)
    apply_mobile_core_ads_tags(
        parent, n_slab=0, n_core=3, ads_fragment_lengths=[2] * n_oh
    )
    comp = list(ads.core_symbols) + list(ads.adsorbate_symbols)
    blmin = build_blmin_from_zs(parent.numbers, ratio=0.7)
    return parent, comp, blmin, ads


def _surface_pt3_oh_parent(
    *, seed: int = 3, n_oh: int = 1
) -> tuple[Atoms, list[str], dict, AdsorbateDefinition, int]:
    cfg = make_pt111_surface_config(
        size=(4, 4, 2),
        vacuum=6.0,
        adsorption_height_min=1.0,
        adsorption_height_max=3.0,
        max_placement_attempts=400 if n_oh == 1 else 600,
    )
    slab = cfg.slab
    ads = _oh_adsorbate_definition(n_oh)
    comp = list(ads.core_symbols) + list(ads.adsorbate_symbols)
    templates = [_oh_template() for _ in range(n_oh)]
    blmin = build_blmin(list(slab.get_chemical_symbols()) + comp, ratio=0.7)
    deposited = create_deposited_cluster(
        comp,
        slab,
        blmin,
        np.random.default_rng(seed),
        cfg,
        adsorbate_definition=ads,
        adsorbate_fragment_template=templates,
    )
    assert deposited is not None
    n_slab = len(slab)
    apply_mobile_core_ads_tags(
        deposited, n_slab=n_slab, n_core=3, ads_fragment_lengths=[2] * n_oh
    )
    return deposited, comp, blmin, ads, n_slab
