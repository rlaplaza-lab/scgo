"""Tests for system_types validation, composition, and policy."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import pytest
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.runner_api import select_scgo_minima_algorithm as runner_select_algorithm
from scgo.surface import make_surface_config
from scgo.surface.deposition import combine_slab_adsorbate, slab_surface_extreme
from scgo.system_types import (
    SYSTEM_TYPE_POLICIES,
    AdsorbateDefinition,
    StructureValidationPolicy,
    _validate_adsorbate_tag_partition,
    as_adsorbate_definition,
    get_system_policy,
    resolve_adsorbate_fragments,
    resolve_adsorbate_run_composition,
    select_scgo_minima_algorithm,
    validate_adsorbate_definition,
    validate_connectivity_policy,
    validate_structure_for_system_type,
    validate_system_type_settings,
)
from scgo.system_types.policy import normalize_cluster_adsorbate_target_mode
from tests.helpers import build_pt111_slab


def _pt_slab_large() -> Atoms:
    return build_pt111_slab(size=(4, 4, 2), vacuum=8.0, pbc=(True, True, False))


def test_surface_adsorbate_fragment_integrity_uses_effective_lengths() -> None:
    """Default adsorbate_fragment_lengths=[] must still enforce fragment integrity."""
    slab = _pt_slab_large()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    surf = make_surface_config(slab)

    # Core Pt atom bonded to O, while H is far away from O (dissociated OH)
    # yet bonded to Pt/slab — so connectivity passes if fragment integrity is skipped,
    # or fails when fragment integrity runs with effective_fragment_lengths=[2].
    mobile = Atoms(
        "PtOH",
        positions=[
            [2.0, 2.0, z_top + 2.0],
            [2.0, 2.0, z_top + 3.8],
            [2.0, 3.6, z_top + 2.0],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = combine_slab_adsorbate(slab, mobile)
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[],
    )
    with pytest.raises(SCGOValidationError, match="fragment|disconnected|integrity"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_cluster_adsorbate",
            surface_config=surf,
            adsorbate_definition=ads_def,
            validation=StructureValidationPolicy(
                enforce_adsorbate_subgraph_integrity=True,
                allow_adsorbate_surface_detachment=True,
            ),
        )


def test_empty_core_surface_adsorbate_allows_detachment() -> None:
    """Empty-core surface adsorbate with allow_adsorbate_surface_detachment=True passes."""
    slab = _pt_slab_large()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    surf = make_surface_config(slab)

    # Two separated intact OH fragments, each contacting the slab, no core atoms.
    mobile = Atoms(
        "OHOH",
        positions=[
            [0.0, 0.0, z_top + 1.8],
            [0.0, 0.0, z_top + 2.76],
            [5.5, 5.5, z_top + 1.8],
            [5.5, 5.5, z_top + 2.76],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = combine_slab_adsorbate(slab, mobile)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )

    ok, msg = validate_connectivity_policy(
        combined,
        uses_surface=True,
        n_slab=len(slab),
        n_core_mobile=0,
        connectivity_factor=1.4,
        use_mic=False,
        allow_cluster_fragmentation=False,
        allow_adsorbate_surface_detachment=True,
    )
    assert ok, msg

    # Default policy auto-enables detachment for empty-core multi-fragment surface deposits.
    validate_structure_for_system_type(
        combined,
        system_type="surface_cluster_adsorbate",
        surface_config=surf,
        adsorbate_definition=ads_def,
        validation=StructureValidationPolicy(connectivity_factor=1.4),
    )


def test_gas_empty_core_multi_fragment_and_min_distance_factor_validation() -> None:
    """Gas-phase multi-fragment adsorbate-only passes; policy structure_min_distance_factor is honored."""
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig

    # Two OH fragments forming one connected dimer (O-O within 1.5*cov threshold):
    # gas-phase adsorbate-only (core_symbols=[]) must not contradict single-component connectivity.
    dimer = Atoms(
        "OHOH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.96],
            [1.6, 0.0, 0.0],
            [1.6, 0.0, 0.96],
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    validate_structure_for_system_type(
        dimer,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        validation=StructureValidationPolicy(connectivity_factor=1.3),
    )

    # A tight Pt2 dimer (2.10 A; covalent sum = 2.72 A -> ratio 0.77) passes at 0.6
    # but must be rejected when ClusterAdsorbateConfig sets structure_min_distance_factor=0.85.
    tight_pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.10, 0.0, 0.0]])
    validate_structure_for_system_type(tight_pt2, system_type="gas_cluster")
    with pytest.raises(SCGOValidationError, match="clashes detected"):
        validate_structure_for_system_type(
            tight_pt2,
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                cluster_adsorbate_config=ClusterAdsorbateConfig(
                    structure_min_distance_factor=0.85
                )
            ),
        )


def test_empty_atoms_and_negative_n_slab_rejected() -> None:
    empty = Atoms()
    ok, msg = validate_connectivity_policy(
        empty,
        uses_surface=False,
        n_slab=0,
        n_core_mobile=0,
        connectivity_factor=1.2,
        use_mic=False,
    )
    assert not ok
    assert msg == "Structure is empty"

    with pytest.raises(SCGOValidationError, match="Structure is empty"):
        validate_structure_for_system_type(empty, system_type="gas_cluster")

    dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    ok_surf, msg_surf = validate_connectivity_policy(
        dimer,
        uses_surface=True,
        n_slab=-1,
        n_core_mobile=1,
        connectivity_factor=1.2,
        use_mic=False,
    )
    assert not ok_surf
    assert "Invalid n_slab=-1" in msg_surf

    with pytest.raises(SCGOValidationError, match="Invalid n_slab=-1"):
        _validate_adsorbate_tag_partition(
            dimer,
            -1,
            AdsorbateDefinition(core_symbols=["Pt"], adsorbate_symbols=["Pt"]),
        )


def test_validate_adsorbate_definition_accepts_core_only_composition_with_lengths() -> (
    None
):
    """Core-only composition with explicit adsorbate_fragment_lengths must succeed."""
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    validate_adsorbate_definition(
        system_type="gas_cluster_adsorbate",
        composition=["Pt", "Pt"],
        adsorbate_definition=ads_def,
        context="ctx",
    )


def test_adsorbate_definition_rejects_bool_and_non_str_symbols_with_prefix() -> None:
    for bad, match in (
        ({"core_symbols": [123]}, "core_symbols"),
        ({"core_symbols": [None]}, "core_symbols"),
        ({"core_symbols": [""]}, "core_symbols"),
        ({"adsorbate_symbols": [123]}, "adsorbate_symbols"),
        ({"adsorbate_fragment_lengths": [True]}, "adsorbate_fragment_lengths"),
        ({"fragment_anchor_index": True}, "fragment_anchor_index"),
        ({"fragment_bond_axis": [True, 1]}, "fragment_bond_axis"),
    ):
        with pytest.raises(SCGOValidationError, match=match):
            AdsorbateDefinition.from_dict(bad)
        with pytest.raises(SCGOValidationError, match=match):
            AdsorbateDefinition(**bad)  # type: ignore[arg-type]

    with pytest.raises(SCGOValidationError, match=r"^myctx:"):
        validate_adsorbate_definition(
            system_type="gas_cluster_adsorbate",
            composition=["Pt", "O", "H"],
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt"],
                adsorbate_symbols=["O", "H"],
                adsorbate_fragment_lengths=[1],
            ),
            context="myctx",
        )

    # Mismatched core_symbols must be rejected instead of silently overwritten.
    with pytest.raises(SCGOValidationError, match="composition must match"):
        validate_adsorbate_definition(
            system_type="gas_cluster_adsorbate",
            composition=["Cu", "Cu", "O", "H"],
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt", "Pt", "Pt"],
                adsorbate_symbols=["O", "H"],
            ),
            context="myctx",
        )

    # surface_adsorbate must reject non-empty core_symbols even when composition is ads-only.
    with pytest.raises(SCGOValidationError, match="does not support metal cores"):
        validate_adsorbate_definition(
            system_type="surface_adsorbate",
            composition=["O", "H"],
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt", "Pt"],
                adsorbate_symbols=["O", "H"],
            ),
            context="myctx",
        )


def test_as_adsorbate_definition_accepts_generic_mapping() -> None:
    mapping = MappingProxyType(
        {
            "core_symbols": ["Pt"],
            "adsorbate_symbols": ["O", "H"],
            "adsorbate_fragment_lengths": [2],
        }
    )
    ads_def = as_adsorbate_definition(mapping)
    assert ads_def is not None
    assert ads_def.core_symbols == ["Pt"]
    assert ads_def.adsorbate_symbols == ["O", "H"]


def test_resolve_adsorbate_fragments_validates_element_types() -> None:
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[],
    )
    with pytest.raises(SCGOValidationError, match="must be ase.Atoms"):
        resolve_adsorbate_fragments(["not_atoms"], ads_def, context="frag")  # type: ignore[list-item]

    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])
    resolved = resolve_adsorbate_fragments(oh, ads_def, context="frag")
    assert len(resolved) == 1
    assert resolved[0].get_chemical_symbols() == ["O", "H"]


def test_resolve_adsorbate_run_composition_preserves_anchor_and_bond_axis() -> None:
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])
    preset = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
        fragment_anchor_index=0,
        fragment_bond_axis=[0, 1],
    )
    ads_def, fragments, full_comp = resolve_adsorbate_run_composition(
        system_type="gas_cluster_adsorbate",
        composition=["Pt", "Pt"],
        adsorbates=oh,
        preset_adsorbate_definition=preset,
        context="run",
    )
    assert ads_def is not None
    assert ads_def.fragment_anchor_index == 0
    assert ads_def.fragment_bond_axis == [0, 1]
    assert fragments is not None and len(fragments) == 1
    assert full_comp == ["Pt", "Pt", "O", "H"]


@pytest.mark.parametrize("bad_n", [0, -1, True, False])
def test_select_scgo_minima_algorithm_rejects_invalid_n_atoms(bad_n: int) -> None:
    with pytest.raises(SCGOValidationError, match="n_atoms >= 1"):
        select_scgo_minima_algorithm(bad_n, "gas_cluster")


@pytest.mark.parametrize(
    ("n_atoms", "system_type", "expected"),
    [
        (3, "surface_cluster", "bh"),
        (5, "surface_cluster", "ga"),
        (2, "gas_cluster", "simple"),
        (3, "gas_cluster_adsorbate", "ga"),
    ],
)
def test_select_scgo_minima_algorithm_matrix(
    n_atoms: int, system_type: Any, expected: str
) -> None:
    assert runner_select_algorithm(n_atoms, system_type) == expected


def test_validate_system_type_settings_type_check_and_message() -> None:
    slab = _pt_slab_large()
    surf = make_surface_config(slab)
    with pytest.raises(
        SCGOValidationError, match=r"Use a surface or surface_\* system type\."
    ):
        validate_system_type_settings(system_type="gas_cluster", surface_config=surf)
    with pytest.raises(SCGOValidationError, match="SurfaceSystemConfig"):
        validate_system_type_settings(
            system_type="surface_cluster",
            surface_config="not_a_config",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "system_type",
    ["not_a_type", "", "GAS_CLUSTER", "gas cluster", None, 3],
)
def test_get_system_policy_rejects_unknown_system_type(system_type: Any) -> None:
    with pytest.raises(SCGOValidationError, match="Unknown system_type") as exc_info:
        get_system_policy(system_type)
    assert "system_type" in str(exc_info.value)


@pytest.mark.parametrize("system_type", sorted(SYSTEM_TYPE_POLICIES))
def test_get_system_policy_returns_policy_for_known_types(system_type: Any) -> None:
    assert get_system_policy(system_type).system_type == system_type


def test_get_system_policy_rejects_unhashable_system_type() -> None:
    with pytest.raises(SCGOValidationError, match="Invalid system_type"):
        get_system_policy(["gas_cluster"])  # type: ignore[arg-type]


def test_normalize_cluster_adsorbate_target_mode_rejects_unknown_mode() -> None:
    with pytest.raises(SCGOValidationError, match="core_restructuring"):
        normalize_cluster_adsorbate_target_mode("core_restructuring")


def test_adsorbate_effective_lengths_and_mobile_tag_validation() -> None:
    """Default effective_fragment_lengths resolves via NEB dims; negative lengths rejected."""
    from scgo.algorithms.partition_metadata import (
        apply_mobile_core_ads_tags,
        resolve_neb_mobile_dims,
    )

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"], adsorbate_symbols=["O", "H"]
    )
    assert resolve_neb_mobile_dims(
        "gas_cluster_adsorbate", ["Pt", "Pt", "O", "H"], ads_def
    ) == (2, 2, [2])

    atoms4 = Atoms(
        "Pt2OH", positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 3.0]]
    )
    with pytest.raises(SCGOValidationError):
        apply_mobile_core_ads_tags(atoms4, 0, 2, [-1, 3])


def test_adsorbate_definition_post_init_validation() -> None:
    """Direct construction validates lengths, anchor, and bond axis; accepts tuple axis."""
    with pytest.raises(SCGOValidationError, match="positive"):
        AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[0],
        )
    with pytest.raises(SCGOValidationError, match="positive"):
        AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[-1, 3],
        )
    with pytest.raises(SCGOValidationError, match="non-negative"):
        AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H"],
            fragment_anchor_index=-1,
        )
    with pytest.raises(SCGOValidationError, match="distinct"):
        AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H"],
            fragment_bond_axis=[0, 0],
        )
    with pytest.raises(SCGOValidationError, match="non-negative"):
        AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H"],
            fragment_bond_axis=[-1, 1],
        )

    ads_tuple = AdsorbateDefinition(
        core_symbols=["Pt"],
        adsorbate_symbols=["O", "H"],
        fragment_bond_axis=(0, 1),
    )
    assert ads_tuple.fragment_bond_axis == [0, 1]


def test_resolve_physical_mic_decoupled_from_comparator_use_mic() -> None:
    """Physical validation MIC follows slab.pbc, independent of comparator_use_mic."""
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.system_types.policy import resolve_physical_mic, resolve_structure_mic

    pbc_slab = build_pt111_slab(size=(2, 2, 2), pbc=(True, True, False))
    cfg_no_comp_mic = SurfaceSystemConfig(slab=pbc_slab, comparator_use_mic=False)

    assert resolve_structure_mic("surface_cluster", cfg_no_comp_mic) is False
    assert resolve_physical_mic("surface_cluster", cfg_no_comp_mic) is True
    assert resolve_physical_mic("gas_cluster", cfg_no_comp_mic) is False

    non_pbc_slab = pbc_slab.copy()
    non_pbc_slab.pbc = False
    assert resolve_physical_mic("surface_cluster", None, atoms=non_pbc_slab) is False

    non_periodic_axis_only = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.0]],
        cell=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=[True, True, False],
    )
    assert (
        resolve_physical_mic("surface_cluster", None, atoms=non_periodic_axis_only)
        is False
    )
