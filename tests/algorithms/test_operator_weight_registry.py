"""Weight-table keys must resolve to registered operators for every setup.

An unmatched key (typo, or an operator not registered for that system type)
silently carries no selector mass; these tests pin table/registry coherence so
such drift fails loudly here instead of skewing selection silently at runtime.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from scgo.algorithms.ga_operators import (
    create_mutation_operators,
    unmatched_operator_weight_keys,
)
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.system_types import AdsorbateDefinition
from scgo.utils.mutation_weights import (
    calculate_system_type_weights,
    get_adaptive_mutation_config,
)
from tests.helpers import build_pt111_slab

_OH = {
    "core_symbols": ["Pt", "Pt", "Pt"],
    "adsorbate_symbols": ["O", "H"],
    "adsorbate_fragment_lengths": [2],
}
_SLAB_SIZE = (2, 2, 3)


def _slab():
    return build_pt111_slab(size=_SLAB_SIZE, vacuum=8.0, orthogonal=False)


def _template(comp, slab=None):
    tmpl = Atoms(symbols=comp, positions=np.zeros((len(comp), 3)), pbc=False)
    if slab is not None:
        tmpl.set_cell(slab.get_cell())
        tmpl.pbc = True
    return tmpl


def _check_consistency(
    system_type,
    comp,
    *,
    n_slab=0,
    adsorbate_definition=None,
    freeze_adsorbate_internal_geometry: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
):
    slab = _slab() if n_slab > 0 else None
    tmpl = _template(comp, slab)
    blmin = build_blmin_from_zs(tmpl.numbers, ratio=0.7)
    fragment_template = (
        [tmpl[-len(adsorbate_definition.adsorbate_symbols) :]]
        if adsorbate_definition is not None
        else None
    )
    _ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=len(comp),
        blmin=blmin,
        rng=np.random.default_rng(0),
        system_type=system_type,
        n_slab=n_slab,
        adsorbate_definition=adsorbate_definition,
        adsorbate_fragment_template=fragment_template,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
    )
    adaptive = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
    )
    candidates = [adaptive["operator_weights"]]
    # Raw system-type tables are freeze-unaware; only check them when the
    # registry still includes every table key (no freeze omission).
    if not freeze_adsorbate_internal_geometry:
        weights, _ = calculate_system_type_weights(
            system_type,
            comp,
            adsorbate_definition=adsorbate_definition,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        )
        candidates.insert(0, weights)
    # Every table key must resolve to a registered operator (typo / drift
    # guard). Registered operators without table mass are allowed: bare
    # slab-target searches deliberately keep in_plane_rotate registered at
    # zero weight for future weight schedules.
    for candidate in candidates:
        assert unmatched_operator_weight_keys(candidate, name_map) == []
    if allow_adsorbate_surface_detachment:
        assert "fragment_detach" in name_map
        assert all("fragment_detach" in c for c in candidates)


@pytest.mark.parametrize("comp", [["Pt"] * 3, ["Au", "Au", "Pt", "Pt"]])
def test_gas_cluster_tables_match_registry(comp):
    _check_consistency("gas_cluster", comp)


def test_exact_gas_weights_match_symmetric_registry():
    """Exact-gas adaptive weights must match the AU/fragment operator registry."""
    comp = ["Pt", "Au", "Au"]
    blmin = build_blmin_from_zs(Atoms(symbols=comp).numbers, ratio=0.7)
    _ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=len(comp),
        blmin=blmin,
        rng=np.random.default_rng(0),
        system_type="gas_cluster",
        target_point_group="C2v",
    )
    assert name_map == {"rattle": 0, "symmetry_fragment": 1}
    for use_adaptive in (True, False):
        adaptive = get_adaptive_mutation_config(
            comp,
            use_adaptive=use_adaptive,
            system_type="gas_cluster",
            target_point_group="C2v",
        )
        assert (
            unmatched_operator_weight_keys(adaptive["operator_weights"], name_map) == []
        )
        assert adaptive["operator_weights"] == {
            "rattle": 0.6,
            "symmetry_fragment": 0.4,
        }


@pytest.mark.parametrize("comp", [["Pt"] * 4, ["Au", "Au", "Pt", "Pt"]])
def test_surface_cluster_tables_match_registry(comp):
    _check_consistency("surface_cluster", comp, n_slab=len(_slab()))


@pytest.mark.parametrize(
    "system_type",
    ["gas_cluster_adsorbate", "surface_cluster_adsorbate"],
)
@pytest.mark.parametrize("freeze_adsorbate_internal_geometry", [False, True])
def test_adsorbate_tables_match_registry(
    system_type, freeze_adsorbate_internal_geometry
):
    ads = AdsorbateDefinition(**_OH)
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    n_slab = len(_slab()) if system_type.startswith("surface") else 0
    _check_consistency(
        system_type,
        comp,
        n_slab=n_slab,
        adsorbate_definition=ads,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
    )


def test_overlap_relief_is_retired_from_adaptive_weights():
    ads = AdsorbateDefinition(**_OH)
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    thawed = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads,
        freeze_adsorbate_internal_geometry=False,
    )
    frozen = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads,
        freeze_adsorbate_internal_geometry=True,
    )
    assert "overlap_relief" not in thawed["operator_weights"]
    assert "overlap_relief" not in frozen["operator_weights"]
    _, name_map = create_mutation_operators(
        ["Au", "Pt", "Pt", "Pt"],
        4,
        {(79, 79): 2.0, (78, 78): 2.0, (78, 79): 2.0, (79, 78): 2.0},
        rng=np.random.default_rng(0),
        system_type="gas_cluster",
    )
    assert "overlap_relief" not in name_map


@pytest.mark.parametrize("comp", [["Pt"] * 4, ["Au", "Au", "Pt", "Pt"]])
def test_bare_surface_tables_match_registry(comp):
    _check_consistency("surface", comp, n_slab=len(_slab()) + len(comp))


def test_surface_adsorbate_table_matches_registry():
    ads = AdsorbateDefinition(**_OH)
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    _check_consistency(
        "surface_adsorbate", comp, n_slab=len(_slab()), adsorbate_definition=ads
    )


def test_unmatched_helper_reports_unknown_keys():
    name_map = {"rattle": 0}
    assert unmatched_operator_weight_keys({"rattle": 1.0}, name_map) == []
    assert unmatched_operator_weight_keys(
        {"rattle": 1.0, "flattning": 0.5}, name_map
    ) == ["flattning"]


@pytest.mark.parametrize(
    "system_type,comp,use_ads,n_slab",
    [
        ("gas_cluster", ["Pt", "Pt", "Au", "Au"], False, 0),
        ("gas_cluster", ["Pt", "Au", "Cu", "Pt", "Au", "Cu"], False, 0),
        ("surface_cluster", ["Pt", "Pt", "Au", "Au"], False, 12),
        ("gas_cluster_adsorbate", ["Pt", "Pt", "Au", "Au", "O", "H"], True, 0),
        (
            "gas_cluster_adsorbate",
            ["Pt", "Au", "Cu", "Pt", "Au", "Cu", "O", "H"],
            True,
            0,
        ),
        ("surface_cluster_adsorbate", ["Pt", "Pt", "Au", "Au", "O", "H"], True, 12),
        ("surface", ["Cu", "Cu", "Pd", "Pd"], False, 16),
        ("surface_adsorbate", ["Cu", "Cu", "Pd", "Pd", "O", "H"], True, 12),
    ],
)
def test_multimetallic_alloy_operators_and_weights_all_system_types(
    system_type, comp, use_ads, n_slab
):
    """Every multimetallic SystemType (including *_adsorbate and ternary) registers and weights alloy moves."""
    if use_ads:
        ads_core = [] if system_type == "surface_adsorbate" else list(comp[:-2])
        ads = AdsorbateDefinition(
            core_symbols=ads_core,
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        )
    else:
        ads = None
    slab = _slab() if n_slab > 0 else None
    tmpl = _template(comp, slab)
    blmin = build_blmin_from_zs(tmpl.numbers, ratio=0.7)
    ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=len(comp),
        blmin=blmin,
        rng=np.random.default_rng(0),
        system_type=system_type,
        n_slab=n_slab,
        adsorbate_definition=ads,
    )
    adaptive = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type=system_type,
        adsorbate_definition=ads,
    )
    weights = adaptive["operator_weights"]
    assert unmatched_operator_weight_keys(weights, name_map) == []
    assert "permutation" in name_map
    assert "shell_swap" in name_map
    assert weights["permutation"] > 0.0
    assert weights["shell_swap"] > 0.0
    if use_ads:
        perm_op = ops[name_map["permutation"]]
        swap_op = ops[name_map["shell_swap"]]
        assert perm_op.target_tags == [0]
        assert perm_op.split_core_tag is True
        assert swap_op.target_tags == [0]
        assert swap_op.split_core_tag is True


@pytest.mark.parametrize(
    "system_type",
    ["gas_cluster_adsorbate", "surface_cluster_adsorbate", "surface_adsorbate"],
)
def test_monometallic_adsorbate_systems_do_not_register_alloy_moves(system_type):
    """Mono-metallic core/slab + O/H adsorbates must not register permutation or shell_swap."""
    comp = ["Pt", "Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=[] if system_type == "surface_adsorbate" else ["Pt"] * 4,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    n_slab = len(_slab()) if system_type.startswith("surface") else 0
    slab = _slab() if n_slab > 0 else None
    tmpl = _template(comp, slab)
    _, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=len(comp),
        blmin=build_blmin_from_zs(tmpl.numbers, ratio=0.7),
        rng=np.random.default_rng(0),
        system_type=system_type,
        n_slab=n_slab,
        adsorbate_definition=ads,
    )
    adaptive = get_adaptive_mutation_config(
        comp,
        use_adaptive=True,
        system_type=system_type,
        adsorbate_definition=ads,
    )
    assert "permutation" not in name_map
    assert "shell_swap" not in name_map
    assert "permutation" not in adaptive["operator_weights"]
    assert "shell_swap" not in adaptive["operator_weights"]


@pytest.mark.parametrize("freeze_ads", [False, True])
def test_surface_cluster_adsorbate_fragment_detach_coherence(freeze_ads: bool):
    """Enabling allow_adsorbate_surface_detachment registers and weights fragment_detach consistently."""
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    _check_consistency(
        "surface_cluster_adsorbate",
        ["Pt", "Pt", "Pt", "O", "H"],
        n_slab=len(_slab()),
        adsorbate_definition=ads,
        freeze_adsorbate_internal_geometry=freeze_ads,
        allow_adsorbate_surface_detachment=True,
    )
