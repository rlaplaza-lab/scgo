"""Partitioned adsorbate GA operators receive non-zero selection weights."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OperationSelector
from numpy.random import Generator, default_rng

from scgo.algorithms.ga_operators import (
    _effective_operator_weight,
    apply_adaptive_operator_params,
    compute_mutation_weights,
    create_mutation_operators,
)
from scgo.system_types import AdsorbateDefinition
from scgo.utils.mutation_weights import (
    _apply_stagnation_boost,
    get_adaptive_mutation_config,
)
from tests.helpers import blmin_for_atoms, build_pt111_slab


def _build_selector(
    ops: list,
    name_map: dict[str, int],
    adaptive: dict,
    *,
    rng: Generator,
) -> OperationSelector:
    apply_adaptive_operator_params(ops, name_map, adaptive)
    weights = compute_mutation_weights(ops, name_map, adaptive)
    return OperationSelector(weights, ops, rng=rng)


def test_partitioned_operators_inherit_base_weights() -> None:
    name_map = {
        "rattle": 0,
        "flattening_core": 1,
        "flattening_ads": 2,
        "in_plane_slide": 3,
        "in_plane_slide_core": 4,
        "in_plane_slide_ads": 5,
        "fragment_reposition": 6,
    }
    base = {
        "flattening": 0.2,
        "in_plane_slide": 0.12,
        "fragment_reposition": 0.25,
    }
    assert _effective_operator_weight("flattening_core", base, name_map) > 0.0
    assert _effective_operator_weight("in_plane_slide_ads", base, name_map) > 0.0
    assert _effective_operator_weight("fragment_reposition", base, name_map) == 0.25
    assert _effective_operator_weight(
        "in_plane_slide", base, name_map
    ) > _effective_operator_weight("in_plane_slide_core", base, name_map)


def test_adsorbate_operator_selector_assigns_weight_to_partitioned_ops() -> None:
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    tmpl = Atoms(symbols=comp, positions=np.zeros((5, 3)), pbc=False)
    ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=5,
        blmin=blmin_for_atoms(tmpl),
        rng=default_rng(0),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads,
        adsorbate_fragment_template=[tmpl[-2:]],
    )
    adaptive = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads,
    )
    selector = _build_selector(ops, name_map, adaptive, rng=default_rng(0))
    increments = np.diff(np.asarray(selector.rho, dtype=float), prepend=0.0)
    assert selector.rho[name_map["flattening_core"]] > 0.0
    assert (
        increments[name_map["fragment_reposition"]] > increments[name_map["rotational"]]
    )


def test_surface_cluster_adsorbate_selector_splits_in_plane_slide_budget() -> None:
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    slab = build_pt111_slab(size=(2, 2, 3), vacuum=8.0, orthogonal=False)
    tmpl = Atoms(symbols=comp, positions=np.zeros((5, 3)), pbc=True, cell=slab.cell)
    ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=5,
        blmin=blmin_for_atoms(tmpl),
        rng=default_rng(0),
        system_type="surface_cluster_adsorbate",
        n_slab=len(slab),
        adsorbate_definition=ads,
        adsorbate_fragment_template=[tmpl[-2:]],
    )
    assert {"in_plane_slide", "in_plane_slide_core", "in_plane_rotate"}.issubset(
        name_map
    )
    adaptive = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads,
    )
    selector = _build_selector(ops, name_map, adaptive, rng=default_rng(0))
    increments = np.diff(np.asarray(selector.rho, dtype=float), prepend=0.0)
    slide_names = ("in_plane_slide", "in_plane_slide_core", "in_plane_slide_ads")
    slide_weights = np.array([increments[name_map[n]] for n in slide_names])
    np.testing.assert_allclose(
        slide_weights / slide_weights.sum(),
        np.array([0.70, 0.15, 0.15]),
        rtol=1e-6,
        atol=1e-9,
    )


def test_zero_weights_uniform_fallback() -> None:
    """All-zero operator weights fall back to a valid uniform selection."""
    comp = ["Pt", "Pt", "Pt"]
    tmpl = Atoms(symbols=comp, positions=np.zeros((3, 3)), pbc=False)
    ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=3,
        blmin=blmin_for_atoms(tmpl),
        rng=default_rng(0),
    )
    adaptive = get_adaptive_mutation_config(comp, use_adaptive=True)
    adaptive["operator_weights"] = dict.fromkeys(name_map, 0.0)

    selector = _build_selector(ops, name_map, adaptive, rng=default_rng(0))

    n_ops = len(ops)
    increments = np.diff(np.asarray(selector.rho, dtype=float), prepend=0.0)
    np.testing.assert_allclose(increments, np.full(n_ops, 1.0 / n_ops))
    drawn = {selector.get_operator() for _ in range(20)}
    assert drawn.issubset(set(ops)) and len(drawn) >= 2


def test_stagnation_boost_propagates_to_partitioned_flattening_weight() -> None:
    name_map = {
        "rattle": 0,
        "flattening_core": 1,
        "flattening_ads": 2,
        "rotational": 3,
        "fragment_reposition": 4,
    }
    base_weights = {
        "rattle": 0.2,
        "flattening": 0.2,
        "rotational": 0.15,
        "fragment_reposition": 0.25,
        "anisotropic_rattle": 0.14,
    }
    boosted = _apply_stagnation_boost(base_weights, 1.0, 1.8)
    assert _effective_operator_weight(
        "flattening_core", boosted, name_map
    ) > _effective_operator_weight("flattening_core", base_weights, name_map)
    assert boosted["fragment_reposition"] > base_weights["fragment_reposition"]
