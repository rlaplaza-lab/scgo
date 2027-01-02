"""Tests for connectivity policy, structural validation gateway, and TS gate parity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms

from scgo.algorithms.partition_metadata import validate_structure_for_ga_storage
from scgo.cluster_adsorbate import ClusterAdsorbateConfig
from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.validation import validate_supported_cluster_deposit
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    normalize_connectivity_factor,
    resolve_connectivity_factor,
    validate_minimum_structure,
    validate_structure_for_system_type,
)
from scgo.system_types.validation import _validate_adsorbate_tag_partition
from scgo.ts_search.transition_state_run import _apply_surface_ts_geometry_gate
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc, slab_surface_extreme
from tests.helpers import build_pt111_slab, disconnected_gas_cluster


def _pt_slab() -> Atoms:
    return build_pt111_slab(size=(2, 2, 2), pbc=(True, True, False))


def _pt_slab_large() -> Atoms:
    # Larger cell so the minimum-image convention (slab pbc) does not merge two
    # well-separated mobile atoms into one connected component.
    return build_pt111_slab(size=(4, 4, 2), pbc=(True, True, False))


def _connected_gas_cluster() -> Atoms:
    """Two Pt atoms at a bonded separation."""
    return Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_resolve_connectivity_factor_precedence() -> None:
    ca = ClusterAdsorbateConfig(structure_connectivity_factor=2.5)
    surf = SurfaceSystemConfig(slab=_pt_slab())

    # Explicit value wins over both configs.
    assert resolve_connectivity_factor(
        1.1, cluster_adsorbate_config=ca, surface_config=surf
    ) == normalize_connectivity_factor(1.1)
    # cluster_adsorbate_config beats surface_config.
    assert resolve_connectivity_factor(
        None, cluster_adsorbate_config=ca, surface_config=surf
    ) == normalize_connectivity_factor(2.5)
    # surface_config beats module default.
    assert resolve_connectivity_factor(
        None, cluster_adsorbate_config=None, surface_config=surf
    ) == normalize_connectivity_factor(surf.structure_connectivity_factor)
    # module default when nothing is set.
    assert resolve_connectivity_factor(
        None, cluster_adsorbate_config=None, surface_config=None
    ) == normalize_connectivity_factor(CONNECTIVITY_FACTOR)


def test_validate_structure_gas_single_component() -> None:
    connected = _connected_gas_cluster()
    fragmented = disconnected_gas_cluster()
    validate_structure_for_system_type(connected, system_type="gas_cluster")
    validate_structure_for_system_type(
        fragmented,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(allow_cluster_fragmentation=True),
    )
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_structure_for_system_type(fragmented, system_type="gas_cluster")
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_minimum_structure(fragmented, system_type="gas_cluster")


def test_validate_structure_surface_fragmentation_toggle() -> None:
    """Two slab-bound mobile subgroups pass only when allow_cluster_fragmentation=True."""
    slab = _pt_slab_large()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    surf = SurfaceSystemConfig(slab=slab)
    mobile = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, z_top + 2.0],
            [0.0, 2.0, z_top + 2.0],
            [6.0, 5.0, z_top + 2.0],
            [6.0, 7.0, z_top + 2.0],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = concatenate_inherit_cell_pbc(slab, mobile)

    validate_structure_for_system_type(
        combined,
        system_type="surface_cluster",
        surface_config=surf,
        validation=StructureValidationPolicy(
            connectivity_factor=1.4, allow_cluster_fragmentation=True
        ),
    )
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_cluster",
            surface_config=surf,
            validation=StructureValidationPolicy(connectivity_factor=1.4),
        )


def test_bare_surface_open_fcc110_and_detached_top_layer() -> None:
    """Open fcc(110) slabs with mobile top layer pass; detached top layers fail."""
    from ase.build import fcc110

    slab = fcc110("Pt", size=(2, 2, 4), vacuum=10.0)
    surf = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    # Valid unmodified fcc(110) has disconnected intra-layer top rows that bond
    # through the 2nd layer and must pass bare surface validation.
    validate_structure_for_system_type(
        slab.copy(), system_type="surface", surface_config=surf
    )
    # Lifting the top layer far away must fail.
    detached = slab.copy()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    detached.positions[detached.positions[:, 2] > z_top - 0.3, 2] += 5.0
    with pytest.raises(SCGOValidationError, match="contact"):
        validate_structure_for_system_type(
            detached, system_type="surface", surface_config=surf
        )


def test_surface_validation_honors_structure_min_distance_factor() -> None:
    """Surface validation forwards ClusterAdsorbateConfig.structure_min_distance_factor."""
    slab = _pt_slab()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    # Pt2 dimer at 2.10 Å (ratio ~0.77 > 0.70 default, < 0.85 configured floor).
    mobile = Atoms(
        "Pt2",
        positions=[[1.0, 1.0, z_top + 2.3], [3.10, 1.0, z_top + 2.3]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = concatenate_inherit_cell_pbc(slab, mobile)
    surf = SurfaceSystemConfig(slab=slab)
    validate_structure_for_system_type(
        combined, system_type="surface_cluster", surface_config=surf
    )
    strict_cfg = ClusterAdsorbateConfig(structure_min_distance_factor=0.85)
    with pytest.raises(SCGOValidationError, match="[Cc]lash|[Tt]oo close"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_cluster",
            surface_config=surf,
            validation=StructureValidationPolicy(cluster_adsorbate_config=strict_cfg),
        )


def test_gateway_honors_cluster_adsorbate_config() -> None:
    atoms = Atoms(
        "Pt2", positions=[[0, 0, 0], [4.0, 0, 0]], cell=[20, 20, 20], pbc=False
    )
    # Default factor (1.2) -> threshold 3.26 < 4.0 -> disconnected -> reject.
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_structure_for_system_type(atoms, system_type="gas_cluster")
    # High factor via ClusterAdsorbateConfig -> connected -> accept.
    cfg = ClusterAdsorbateConfig(structure_connectivity_factor=3.0)
    validate_structure_for_system_type(
        atoms,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(cluster_adsorbate_config=cfg),
    )


def test_gas_adsorbate_requires_whole_region_connectivity() -> None:
    core = Atoms(
        "Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[20, 20, 20], pbc=False
    )
    fragment = Atoms("O", positions=[[15.0, 0, 0]], cell=[20, 20, 20], pbc=False)
    combined = core + fragment
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_structure_for_system_type(
            combined, system_type="gas_cluster_adsorbate"
        )


def test_gas_adsorbate_rejects_clashing_minimum() -> None:
    """Overlapping atoms must be rejected at the gateway."""
    clashing = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    with pytest.raises(SCGOValidationError, match="Atomic clashes detected"):
        validate_structure_for_system_type(clashing, system_type="gas_cluster")


def test_ga_storage_rejects_fragmented_bare_cluster() -> None:
    err = validate_structure_for_ga_storage(
        disconnected_gas_cluster(),
        surface_mode=False,
        n_slab=0,
        system_type="gas_cluster",
        surface_config=None,
    )
    assert err is not None and "not connected" in err
    assert (
        validate_structure_for_ga_storage(
            _connected_gas_cluster(),
            surface_mode=False,
            n_slab=0,
            system_type="gas_cluster",
            surface_config=None,
        )
        is None
    )


def test_bh_ga_simple_share_validation_helper() -> None:
    """All three optimizers resolve the same rejection semantics."""
    from scgo.algorithms.basinhopping_go import validate_minimum_structure as bh_v
    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        validate_minimum_structure as ga_v,
    )
    from scgo.algorithms.simple_go import validate_minimum_structure as simple_v

    assert bh_v is ga_v is simple_v is validate_minimum_structure


def test_surface_validation_mic_true() -> None:
    cell = [10.0, 10.0, 20.0]
    slab = Atoms(
        "Pt2", positions=[[0.0, 0, 0], [1.0, 0, 0]], cell=cell, pbc=[True, True, False]
    )
    n_slab = len(slab)
    z_top = slab_surface_extreme(slab, 2, upper=True)

    def _combined(x0: float, x1: float) -> Atoms:
        mobile = Atoms(
            "Pt2",
            positions=[[x0, 0, z_top + 2.2], [x1, 0, z_top + 2.2]],
            cell=cell,
            pbc=[True, True, False],
        )
        return concatenate_inherit_cell_pbc(slab, mobile)

    # Real-space 7.1 A apart, 2.9 A apart through the x-periodic image:
    # inside the 1.2 Pt-Pt cutoff (3.26 A) and outside the 0.7 steric floor.
    combined = _combined(0.5, 7.6)
    # use_mic=False -> genuinely disconnected -> rejected.
    ok, _ = validate_supported_cluster_deposit(
        combined, n_slab, surface_normal_axis=2, use_mic=False
    )
    assert not ok
    # use_mic=True -> bonded through the periodic image and slab-bound -> accepted.
    ok, _ = validate_supported_cluster_deposit(
        combined, n_slab, surface_normal_axis=2, use_mic=True
    )
    assert ok


def _surface_adsorbate_valid() -> tuple[Atoms, SurfaceSystemConfig]:
    slab = _pt_slab()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    mobile = Atoms(
        "Pt", positions=[[0.0, 0.0, z_top + 2.0]], cell=slab.cell, pbc=slab.pbc
    )
    combined = concatenate_inherit_cell_pbc(slab, mobile)
    surf = SurfaceSystemConfig(slab=slab)
    return combined, surf


def test_ts_gate_matches_go_gate() -> None:
    combined, surf = _surface_adsorbate_valid()
    ads_def = AdsorbateDefinition(core_symbols=[], adsorbate_symbols=["Pt"])

    # GO path accepts it.
    validate_minimum_structure(
        combined,
        system_type="surface_adsorbate",
        surface_config=surf,
        adsorbate_definition=ads_def,
    )

    # TS path routes through the same gate -> stays "success".
    results: list[dict[str, Any]] = [
        {
            "status": "success",
            "reactant_structure": combined,
            "product_structure": combined,
            "transition_state": combined,
        }
    ]
    _apply_surface_ts_geometry_gate(
        results,
        surface_config=surf,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
    )
    assert results[0]["status"] == "success"


def test_ts_gate_parity_honors_cluster_adsorbate_config() -> None:
    """TS gate re-resolves the factor from ClusterAdsorbateConfig (parity with GO)."""
    slab = _pt_slab_large()
    z_top = slab_surface_extreme(slab, 2, upper=True)
    surf = SurfaceSystemConfig(slab=slab)
    ads_def = AdsorbateDefinition(core_symbols=[], adsorbate_symbols=["Pt", "Pt"])

    # Two separate Pt atoms ~5.0 A apart, each slab-bound. With MIC on the (large)
    # slab the in-plane image distance stays ~5.0 A, so at factor 1.4
    # the Pt-Pt threshold (~3.8 A) is below 5.0 A -> two components -> rejected by
    # both GO and TS gates; at factor 3.0 (~8.2 A) -> one component -> accepted.
    def _two_pt(separation: float) -> Atoms:
        mobile = Atoms(
            "Pt2",
            positions=[
                [0.0, 0.0, z_top + 2.0],
                [separation, 0.0, z_top + 2.0],
            ],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        return concatenate_inherit_cell_pbc(slab, mobile)

    tight = _two_pt(5.0)
    assert not validate_supported_cluster_deposit(  # sanity: two components
        tight,
        len(slab),
        surface_normal_axis=2,
        connectivity_factor=1.4,
        use_mic=False,
    )[0]

    # GO acceptance under the permissive config.
    permissive = ClusterAdsorbateConfig(structure_connectivity_factor=3.0)
    validate_minimum_structure(
        tight,
        system_type="surface_adsorbate",
        surface_config=surf,
        adsorbate_definition=ads_def,
        validation=StructureValidationPolicy(cluster_adsorbate_config=permissive),
    )

    # TS gate, called WITHOUT an explicit connectivity_factor so the config is
    # actually exercised (gateway precedence: explicit float wins over config).
    results: list[dict[str, Any]] = [
        {
            "status": "success",
            "reactant_structure": tight,
            "product_structure": tight,
            "transition_state": tight,
        }
    ]
    _apply_surface_ts_geometry_gate(
        results,
        surface_config=surf,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
        validation=StructureValidationPolicy(cluster_adsorbate_config=permissive),
    )
    assert results[0]["status"] == "success"

    # The default factor (no config) must still reject the same structure.
    rejected: list[dict[str, Any]] = [
        {
            "status": "success",
            "reactant_structure": tight,
            "product_structure": tight,
            "transition_state": tight,
        }
    ]
    _apply_surface_ts_geometry_gate(
        rejected,
        surface_config=surf,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
    )
    assert rejected[0]["status"] == "failed"


def test_adsorbate_tag_partition_accepts_correct_tags() -> None:
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "O"],
        adsorbate_fragment_lengths=[2],
    )
    atoms = Atoms(
        "Pt2O2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [4.5, 0.0, 0.0],
            [5.7, 0.0, 0.0],
        ],
    )
    atoms.set_tags([0, 0, 1, 1])
    _validate_adsorbate_tag_partition(atoms, 0, ads_def)
    validate_minimum_structure(
        atoms,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
    )


def test_adsorbate_tag_partition_rejects_mistagged() -> None:
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "O"],
        adsorbate_fragment_lengths=[2],
    )
    atoms = Atoms(
        "Pt2O2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [4.5, 0.0, 0.0],
            [5.7, 0.0, 0.0],
        ],
    )
    atoms.set_tags([0, 1, 0, 1])
    with pytest.raises(SCGOValidationError, match="tag partition"):
        _validate_adsorbate_tag_partition(atoms, 0, ads_def)
    with pytest.raises(SCGOValidationError, match="tag partition"):
        validate_minimum_structure(
            atoms,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads_def,
        )


def test_validate_minimum_structure_forwards_binding_penetration_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``validate_minimum_structure`` forwards ``binding_penetration_tolerance_a``."""
    captured: dict[str, object] = {}

    def _capture(atoms: Atoms, **kwargs: Any) -> None:
        _ = atoms
        captured.update(kwargs)

    monkeypatch.setattr(
        "scgo.system_types.validation.validate_structure_for_system_type",
        _capture,
    )
    validate_minimum_structure(
        Atoms("Pt", positions=[[0.0, 0.0, 0.0]]),
        system_type="gas_cluster",
        validation=StructureValidationPolicy(binding_penetration_tolerance_a=0.35),
    )
    forwarded = captured.get("validation")
    assert isinstance(forwarded, StructureValidationPolicy)
    assert forwarded.binding_penetration_tolerance_a == pytest.approx(0.35)


def test_bare_surface_validation_enforces_steric_clash_without_n_slab_deposit() -> None:
    slab = _pt_slab()
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    clashing = slab.copy()
    clashing.positions[-1] = clashing.positions[-2] + np.array([0.1, 0.0, 0.0])
    with pytest.raises(SCGOValidationError, match="Atomic clashes detected"):
        validate_structure_for_system_type(
            clashing,
            system_type="surface",
            surface_config=cfg,
            n_slab=len(slab),
        )


def test_surface_adsorbate_mobile_top_slab_rejects_detached_top_layer() -> None:
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=10.0, pbc=(True, True, False))
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    z_top = float(slab.positions[:, 2].max())
    ads = Atoms("CO", positions=[[1.0, 1.0, z_top + 1.8], [1.0, 1.0, z_top + 2.95]])
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
    )
    combined = slab.copy() + ads
    # Lift the mobile top slab layer + adsorbate by 6 Å so top slab detaches from bottom.
    top_mask = combined.positions[: len(slab), 2] > (z_top - 0.5)
    combined.positions[: len(slab)][top_mask, 2] += 6.0
    combined.positions[len(slab) :, 2] += 6.0

    with pytest.raises(SCGOValidationError, match="contact"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_adsorbate",
            surface_config=cfg,
            n_slab=len(slab),
            adsorbate_definition=ads_def,
            validation=StructureValidationPolicy(n_slab_deposit=None),
        )


def test_gas_cluster_adsorbate_exempts_rigid_short_bond_from_elevated_min_dist() -> (
    None
):
    """Rigid N2 (1.10 A, ratio ~0.775) passes gas validation at min_distance_factor=0.85."""
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["N", "N"],
        adsorbate_fragment_lengths=[2],
    )
    strict = StructureValidationPolicy(
        cluster_adsorbate_config=ClusterAdsorbateConfig(
            structure_min_distance_factor=0.85
        )
    )
    valid = Atoms(
        "Pt2N2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.50, 0.0, 0.0],
            [0.0, 0.0, 2.00],
            [0.0, 0.0, 3.10],
        ],
    )
    validate_structure_for_system_type(
        valid,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        validation=strict,
    )
    for idx, col, val in (
        (1, 0, 2.10),
        (3, 2, 2.30),
    ):  # core clash & N-N hard-cap fusion
        bad = valid.copy()
        bad.positions[idx, col] = val
        with pytest.raises(SCGOValidationError, match="Atomic clashes detected"):
            validate_structure_for_system_type(
                bad,
                system_type="gas_cluster_adsorbate",
                adsorbate_definition=ads_def,
                validation=strict,
            )


def test_bare_surface_unreordered_config_slab_infers_n_slab_deposit() -> None:
    """Unreordered surface_config.slab still infers n_slab_deposit=part.n_fixed."""
    from scgo.surface.partition import prepare_slab_search_surface_config

    slab = build_pt111_slab(size=(2, 2, 3), vacuum=10.0, pbc=(True, True, False))
    z_top = float(slab.positions[:, 2].max())
    top_idx = [i for i, z in enumerate(slab.positions[:, 2]) if z > z_top - 0.3]
    bot_idx = [i for i in range(len(slab)) if i not in top_idx]
    unreordered_cfg = SurfaceSystemConfig(
        slab=slab[top_idx + bot_idx],
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    prepared_cfg, part = prepare_slab_search_surface_config(unreordered_cfg)
    stored = prepared_cfg.slab.copy()
    validate_structure_for_system_type(
        stored, system_type="surface", surface_config=unreordered_cfg
    )
    detached = stored.copy()
    detached.positions[part.n_fixed :, 2] += 6.0
    with pytest.raises(SCGOValidationError, match="contact"):
        validate_structure_for_system_type(
            detached, system_type="surface", surface_config=unreordered_cfg
        )
