"""Tests for slab-as-target search partition helpers."""

from __future__ import annotations

import pytest
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import (
    prepare_slab_search_surface_config,
    resolve_slab_search_partition,
    validate_slab_search_config,
)
from scgo.system_types import (
    AdsorbateDefinition,
    get_system_policy,
    resolve_search_mobile_composition,
    validate_structure_for_system_type,
    validate_system_type_settings,
)
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc
from tests.helpers import build_layered_slab


def test_validate_slab_search_config_rejects_fully_frozen() -> None:
    cfg = SurfaceSystemConfig(slab=build_layered_slab(), fix_all_slab_atoms=True)
    with pytest.raises(SCGOValidationError, match="fix_all_slab_atoms=False"):
        validate_slab_search_config(cfg)


def test_resolve_slab_search_partition_top_layer() -> None:
    cfg = SurfaceSystemConfig(
        slab=build_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    part = resolve_slab_search_partition(cfg)
    assert part.n_fixed == 4
    assert part.n_mobile_slab == 2
    assert set(part.mobile_slab_indices) == {4, 5}


def test_prepare_slab_search_surface_config_contiguous_prefix() -> None:
    # Scramble layer order: put top-layer atoms first in the input slab.
    slab = build_layered_slab()[[4, 5, 0, 1, 2, 3]]
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    new_cfg, part = prepare_slab_search_surface_config(cfg)
    assert list(part.fixed_indices) == list(range(part.n_fixed))
    assert list(part.mobile_slab_indices) == list(range(part.n_fixed, part.n_slab))
    z = new_cfg.slab.get_positions()[:, 2]
    assert z[: part.n_fixed].max() < z[part.n_fixed :].min()


def test_prepare_slab_search_preserves_defect_bias_probability() -> None:
    cfg = SurfaceSystemConfig(
        slab=build_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        defect_bias_probability=0.7,
    )
    new_cfg, _ = prepare_slab_search_surface_config(cfg)
    assert new_cfg.defect_bias_probability == 0.7
    assert new_cfg.fix_all_slab_atoms is False


def test_system_policies_for_new_types() -> None:
    bare = get_system_policy("surface")
    ads = get_system_policy("surface_adsorbate")
    assert bare.slab_is_search_target and not bare.has_adsorbate
    assert ads.slab_is_search_target and ads.has_adsorbate
    assert bare.uses_surface and ads.uses_surface


def test_validate_system_type_settings_requires_layer_policy() -> None:
    cfg = SurfaceSystemConfig(
        slab=build_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=None,
        n_fix_bottom_slab_layers=None,
    )
    with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
        validate_system_type_settings(system_type="surface", surface_config=cfg)


def test_resolve_search_mobile_composition_surface() -> None:
    cfg = SurfaceSystemConfig(
        slab=build_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    mobile = resolve_search_mobile_composition(
        system_type="surface", composition=[], surface_config=cfg
    )
    assert mobile == list(part.mobile_slab_symbols)


def test_resolve_search_mobile_composition_requires_surface_config() -> None:
    with pytest.raises(SCGOValidationError, match="requires surface_config"):
        resolve_search_mobile_composition(
            system_type="surface",
            composition=[],
            surface_config=None,
        )


def test_resolve_search_mobile_composition_slab_plus_adsorbate() -> None:
    cfg = SurfaceSystemConfig(
        slab=build_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    mobile = resolve_search_mobile_composition(
        system_type="surface_adsorbate",
        composition=["O", "H"],
        surface_config=cfg,
        adsorbate_definition=ads,
    )
    assert mobile == list(part.mobile_slab_symbols) + ["O", "H"]


def test_surface_adsorbate_unreordered_slab_passes_two_stage_validation() -> None:
    """Bug 1.1: Unreordered surface_adsorbate structure passes two-stage validation via atoms_for_surface."""
    slab = build_layered_slab()[[4, 5, 0, 1, 2, 3]]
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    part = resolve_slab_search_partition(cfg)
    assert part.fixed_indices != tuple(range(part.n_fixed))

    top_pos = slab.get_positions()[0]
    oh = Atoms(
        "OH",
        positions=[
            [top_pos[0], top_pos[1], top_pos[2] + 1.4],
            [top_pos[0], top_pos[1], top_pos[2] + 2.37],
        ],
    )
    combined = concatenate_inherit_cell_pbc(slab, oh)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    validate_structure_for_system_type(
        combined,
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads_def,
    )
