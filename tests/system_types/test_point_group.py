"""Point-group policy and structural validation gates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import get_tag
from scgo.symmetry.analyze import (
    analyze_cluster_symmetry,
    analyze_positions,
    molsymm_analysis_for_core,
)
from scgo.symmetry.metadata import (
    TAG_POINT_GROUP,
    TAG_POINT_GROUP_BROKEN,
    decode_point_group_subgroups,
)
from scgo.symmetry.policy import (
    contains_required_point_group,
    enforce_exact_symmetry,
    normalize_point_group,
)
from scgo.symmetry.representatives import (
    displace_core_representatives_along_free_axes,
    symmetrize_cluster_core,
)
from scgo.symmetry.validate import apply_point_group_validation
from scgo.system_types.structure_validation import StructureValidationPolicy
from tests.helpers import pt4_td_atoms, water_c2v_atoms


def test_default_params_expose_symmetry_keys() -> None:
    from scgo.param_presets import default_params_top_level_keys, get_default_params

    keys = default_params_top_level_keys()
    assert "target_point_group" in keys
    assert "symmetry_tol" in keys
    assert "symmetry_rmsd_max" in keys
    params = get_default_params()
    assert params["target_point_group"] is None
    assert params["symmetry_tol"] == 1e-3
    assert params["symmetry_rmsd_max"] == 0.05


def test_normalize_and_subgroup_rule() -> None:
    assert normalize_point_group("c2v") == "C2v"
    assert normalize_point_group("c2V") == "C2v"
    assert normalize_point_group("C_2v") == "C2v"
    assert normalize_point_group("T_d") == "Td"
    assert normalize_point_group("OH") == "Oh"
    assert normalize_point_group("C3i") == "S6"
    assert normalize_point_group("S2") == "Ci"
    assert normalize_point_group("C1h") == "Cs"
    assert normalize_point_group("C1v") == "Cs"
    water = analyze_cluster_symmetry(water_c2v_atoms())
    assert water.point_group == "C2v"
    assert contains_required_point_group(
        water.point_group, "C2v", detected_subgroups=water.subgroups
    )
    assert contains_required_point_group(
        water.point_group, "Cs", detected_subgroups=water.subgroups
    )
    assert not contains_required_point_group(
        water.point_group, "Td", detected_subgroups=water.subgroups
    )
    # Detected Cs does not satisfy a C2v target.
    assert not contains_required_point_group(
        "Cs", "C2v", detected_subgroups=["C1", "Cs"]
    )
    # Infinite groups contain finite axial subgroups even when molsymm omits them.
    assert contains_required_point_group(
        "Dinfh", "C2v", detected_subgroups=["C1", "Cs", "Ci", "Cinfv", "Dinfh"]
    )
    assert contains_required_point_group("Kh", "Oh", detected_subgroups=["C1", "Kh"])
    assert contains_required_point_group(
        "D3d", "C3i", detected_subgroups=["C1", "S6", "D3d"]
    )
    assert not contains_required_point_group(
        "Dinfh", "Td", detected_subgroups=["C1", "Cs", "Ci", "Cinfv", "Dinfh"]
    )


def test_enforce_exact_only_for_gas_cluster() -> None:
    assert enforce_exact_symmetry("gas_cluster")
    assert not enforce_exact_symmetry("surface_cluster")
    assert not enforce_exact_symmetry("gas_cluster_adsorbate")


def test_reconstruct_round_trip() -> None:
    atoms = water_c2v_atoms()
    rng = np.random.default_rng(7)
    rebuilt = displace_core_representatives_along_free_axes(
        atoms, rng, strength=0.05, tol=1e-2
    )
    assert rebuilt is not None
    assert not np.allclose(rebuilt.get_positions(), atoms.get_positions())
    assert analyze_cluster_symmetry(rebuilt, tol=1e-2).point_group == "C2v"

    assert (
        displace_core_representatives_along_free_axes(
            atoms, np.random.default_rng(7), strength=0.05, tol=1e-2, point_group="Td"
        )
        is None
    )


def test_gas_validation_keeps_valid_and_rejects_break() -> None:
    mild = water_c2v_atoms()
    pos = mild.get_positions()
    pos[0, 0] += 0.01
    mild.set_positions(pos)
    before = mild.get_positions().copy()
    fixed = apply_point_group_validation(
        mild,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(
            target_point_group="C2v",
            symmetry_tol=1e-2,
            symmetry_rmsd_max=1.0,
        ),
    )
    # Already contains C2v at this tol: tag only, do not rewrite.
    assert get_tag(fixed, TAG_POINT_GROUP) == "C2v"
    assert (fixed.get_positions() == before).all()

    check_only = water_c2v_atoms()
    cpos = check_only.get_positions()
    cpos[1, 0] += 0.05
    check_only.set_positions(cpos)
    before = check_only.get_positions().copy()
    # Asymmetric H shift loses C2v; rewrite=False raises and never moves atoms.
    with pytest.raises(SCGOValidationError, match="does not contain required 'C2v'"):
        apply_point_group_validation(
            check_only,
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                target_point_group="C2v",
                symmetry_tol=1e-3,
                symmetry_rmsd_max=0.05,
            ),
            rewrite=False,
        )
    assert (check_only.get_positions() == before).all()

    broken = water_c2v_atoms()
    bpos = broken.get_positions()
    bpos[1] = [1.5, 0.2, 0.8]
    broken.set_positions(bpos)
    with pytest.raises(SCGOValidationError, match="symmetrize failed"):
        apply_point_group_validation(
            broken,
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                target_point_group="C2v",
                symmetry_tol=1e-3,
                symmetry_rmsd_max=0.05,
            ),
        )


def test_no_target_ignores_analysis_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms = water_c2v_atoms()

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise SCGOValidationError("analysis failed")

    monkeypatch.setattr(
        "scgo.symmetry.analyze.analyze_cluster_symmetry",
        _boom,
    )
    out = apply_point_group_validation(
        atoms,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(target_point_group=None),
    )
    assert out is atoms


def test_surface_soft_path_allows_broken_symmetry() -> None:
    atoms = water_c2v_atoms()
    pos = atoms.get_positions()
    pos[1, 0] += 0.5
    atoms.set_positions(pos)
    out = apply_point_group_validation(
        atoms,
        system_type="surface_cluster",
        n_slab=0,
        validation=StructureValidationPolicy(
            target_point_group="C2v",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.01,
        ),
    )
    assert bool(get_tag(out, TAG_POINT_GROUP_BROKEN, False))


def test_symmetrize_cluster_core_rms() -> None:
    atoms = water_c2v_atoms()
    pos = atoms.get_positions()
    pos[0, 0] += 0.02
    atoms.set_positions(pos)
    before = atoms.get_positions().copy()
    rewritten, rms, sym = symmetrize_cluster_core(
        atoms, point_group="C2v", tol=1e-2, rmsd_max=1.0
    )
    assert sym.point_group == "C2v"
    assert rms > 0.0
    assert not (rewritten.get_positions() == before).all()


def test_dinfh_contains_c2v_without_rewrite() -> None:
    """Diatomic Dinfh satisfies C2v without rewrite; 3-atom linear CO2 satisfies Cinfv but rejects bent C2v."""
    diatomic = Atoms("Pt2", positions=[[0, 0, -1.25], [0, 0, 1.25]])
    before_pt = diatomic.get_positions().copy()
    out_pt = apply_point_group_validation(
        diatomic,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(
            target_point_group="C2v",
            symmetry_tol=1e-2,
            symmetry_rmsd_max=1.0,
        ),
    )
    assert (out_pt.get_positions() == before_pt).all()
    assert get_tag(out_pt, TAG_POINT_GROUP) == "Dinfh"

    co2 = Atoms("CO2", positions=[[0, 0, 0], [0, 0, -1.16], [0, 0, 1.16]])
    before_co2 = co2.get_positions().copy()
    out_co2 = apply_point_group_validation(
        co2,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(
            target_point_group="Cinfv",
            symmetry_tol=1e-2,
            symmetry_rmsd_max=1.0,
        ),
    )
    assert (out_co2.get_positions() == before_co2).all()
    assert get_tag(out_co2, TAG_POINT_GROUP) == "Dinfh"

    with pytest.raises(SCGOValidationError, match="does not contain required 'C2v'"):
        apply_point_group_validation(
            co2.copy(),
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                target_point_group="C2v",
                symmetry_tol=1e-2,
                symmetry_rmsd_max=1.0,
            ),
        )


def test_apply_symmetry_tags_clears_target() -> None:
    from scgo.symmetry.metadata import (
        TAG_TARGET_POINT_GROUP,
        apply_symmetry_tags,
        read_symmetry_tags,
    )

    atoms = water_c2v_atoms()
    sym = analyze_cluster_symmetry(atoms)
    apply_symmetry_tags(atoms, sym, target_point_group="C2v")
    assert read_symmetry_tags(atoms)[TAG_TARGET_POINT_GROUP] == "C2v"
    apply_symmetry_tags(atoms, sym, target_point_group=None)
    assert TAG_TARGET_POINT_GROUP not in read_symmetry_tags(atoms)


def test_symmetry_tags_round_trip_extxyz() -> None:
    """Subgroup string lists must survive ASE extxyz ``_JSON`` nesting."""
    from io import StringIO

    from ase.io import read, write

    from scgo.symmetry.metadata import (
        TAG_POINT_GROUP_SUBGROUPS,
        TAG_REPRESENTATIVES,
        apply_symmetry_tags,
        read_symmetry_tags,
    )

    atoms = water_c2v_atoms()
    sym = analyze_cluster_symmetry(atoms)
    apply_symmetry_tags(atoms, sym, target_point_group="C2v")
    before = read_symmetry_tags(atoms)

    buf = StringIO()
    write(buf, atoms, format="extxyz")
    buf.seek(0)
    restored = read(buf, format="extxyz")
    assert isinstance(restored, Atoms)
    after = read_symmetry_tags(restored)

    assert after[TAG_POINT_GROUP_SUBGROUPS] == before[TAG_POINT_GROUP_SUBGROUPS]
    assert after[TAG_REPRESENTATIVES] == before[TAG_REPRESENTATIVES]
    assert (
        ",".join(after[TAG_POINT_GROUP_SUBGROUPS])
        == restored.info["key_value_pairs"][TAG_POINT_GROUP_SUBGROUPS]
    )


def test_rewrite_restores_mirror_on_mild_break() -> None:
    """A mild H shift that still contains C2v is snapped by symmetrize."""
    atoms = water_c2v_atoms()
    pos = atoms.get_positions()
    pos[1, 0] += 0.04
    atoms.set_positions(pos)
    before = atoms.get_positions().copy()
    o_h1 = float(np.linalg.norm(before[1] - before[0]))
    o_h2 = float(np.linalg.norm(before[2] - before[0]))
    assert abs(o_h1 - o_h2) > 1e-4
    rewritten, rms, sym = symmetrize_cluster_core(
        atoms, point_group="C2v", tol=1e-3, rmsd_max=1.0
    )
    after = rewritten.get_positions()
    assert rms > 0.0
    assert not np.allclose(after, before, atol=1e-8)
    assert sym.point_group == "C2v"
    # Symmetrize equalizes the two O–H bonds (mirror partners).
    assert (
        abs(
            float(np.linalg.norm(after[1] - after[0]))
            - float(np.linalg.norm(after[2] - after[0]))
        )
        < 1e-6
    )


def test_apply_point_group_validation_rewrite_restores_perturbed_td() -> None:
    atoms = pt4_td_atoms()
    rng = np.random.default_rng(7)
    atoms.set_positions(atoms.get_positions() + rng.normal(scale=0.015, size=(4, 3)))
    assert analyze_cluster_symmetry(atoms, tol=1e-3).point_group == "C1"

    atoms.set_constraint(FixAtoms(indices=[0]))
    fixed = apply_point_group_validation(
        atoms,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(
            target_point_group="Td",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
        rewrite=True,
    )
    sym_after = analyze_cluster_symmetry(fixed, tol=1e-3)
    assert sym_after.point_group == "Td"

    broken = pt4_td_atoms()
    bpos = broken.get_positions()
    bpos[0] += [0.4, 0.25, -0.3]
    broken.set_positions(bpos)
    with pytest.raises(SCGOValidationError, match="symmetrize failed"):
        apply_point_group_validation(
            broken,
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                target_point_group="Td",
                symmetry_tol=1e-3,
                symmetry_rmsd_max=0.05,
            ),
            rewrite=True,
        )


def test_policy_normalization_and_infinite_group_containment() -> None:
    assert normalize_point_group("___") is None
    assert normalize_point_group("_ _") is None
    assert normalize_point_group("   ") is None

    assert not contains_required_point_group("Kh", "BOGUS")
    assert not contains_required_point_group("Kh", "S3")
    assert not contains_required_point_group("Kh", "C2d")
    assert contains_required_point_group("Kh", "D12h")
    assert contains_required_point_group("Kh", "Oh")

    assert contains_required_point_group("Dinfh", "D8h")
    assert contains_required_point_group("Dinfh", "C12v")
    assert contains_required_point_group("Dinfh", "S10")
    assert not contains_required_point_group("Dinfh", "Td")
    assert not contains_required_point_group("Dinfh", "BOGUS")

    assert contains_required_point_group("Cinfv", "C12v")
    assert contains_required_point_group("Cinfv", "C9")
    assert not contains_required_point_group("Cinfv", "D2h")
    assert not contains_required_point_group("Cinfv", "C2h")


def test_analyze_and_symmetrize_reject_nonfinite_and_invalid_tol() -> None:
    nan_pos = np.array([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    inf_pos = np.array([[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_positions([78, 78], nan_pos)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_positions([78, 78], inf_pos)
    with pytest.raises(
        SCGOValidationError, match="Symmetry tolerance must be finite and > 0"
    ):
        analyze_positions(
            [78, 78], np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]), tol=0.0
        )
    with pytest.raises(
        SCGOValidationError, match="Symmetry tolerance must be finite and > 0"
    ):
        analyze_positions(
            [78, 78], np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]), tol=float("nan")
        )

    nan_atoms = Atoms("Pt2", positions=nan_pos)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_cluster_symmetry(nan_atoms)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        molsymm_analysis_for_core(nan_atoms)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        symmetrize_cluster_core(nan_atoms, point_group="Dinfh")


def test_decode_point_group_subgroups_whitespace() -> None:
    assert decode_point_group_subgroups(" C1 , Cs , C2v ") == ["C1", "Cs", "C2v"]
    assert decode_point_group_subgroups("") == []
    assert decode_point_group_subgroups(None) == []


def test_symmetrize_escalates_past_incomplete_order_boundary() -> None:
    """Boundary tolerances yielding an incomplete group order must advance the ladder."""
    c2v_pt8 = Atoms(
        "Pt8",
        positions=[
            [1.35, 0.0, 1.30],
            [-1.35, 0.0, 1.30],
            [0.0, 1.35, 0.0],
            [0.0, -1.35, 0.0],
            [1.35, 0.0, -1.30],
            [-1.35, 0.0, -1.30],
            [0.0, 1.95, 2.15],
            [0.0, -1.95, 2.15],
        ],
    )
    near_c2v = c2v_pt8.copy()
    near_c2v.set_positions(
        near_c2v.get_positions()
        + np.random.default_rng(13).normal(scale=0.001, size=near_c2v.positions.shape)
    )
    assert analyze_cluster_symmetry(near_c2v, tol=1e-3).point_group == "C1"

    rewritten, rms, sym = symmetrize_cluster_core(
        near_c2v, point_group="C2v", tol=1e-3, rmsd_max=0.05
    )
    assert sym.point_group == "C2v"
    assert sym.order >= 4
    assert 0.0 < rms <= 0.05
    assert analyze_cluster_symmetry(rewritten, tol=1e-6).point_group == "C2v"


def test_symmetrize_cluster_core_linear_dinfh_to_d2h() -> None:
    # Diatomic (n=2) targeting finite D2h legitimately uses linear Dinfh supergroup.
    diat = Atoms(
        "Pt2",
        positions=[[-1.25, 0.0, 0.0], [1.25, 0.0, 0.0]],
        cell=[16.0, 16.0, 16.0],
    )
    sym_atoms, rms, sym_info = symmetrize_cluster_core(
        diat, point_group="D2h", tol=0.05
    )
    assert len(sym_atoms) == 2
    assert rms < 1e-6
    assert sym_info.point_group == "Dinfh"

    # Linear n>=3 cluster targeting finite D2h must NOT lock to linear Dinfh.
    lin = Atoms(
        "Pt3",
        positions=[[-2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[16.0, 16.0, 16.0],
    )
    with pytest.raises(SCGOValidationError, match="Cannot select point group"):
        symmetrize_cluster_core(lin, point_group="D2h", tol=0.05)


def test_validate_structure_does_not_mutate_positions_on_invalid_layout() -> None:
    """Invalid slab prefix or mobile symbols raise BEFORE in-place point-group symmetrization."""
    from scgo.system_types import (
        AdsorbateDefinition,
        validate_structure_for_system_type,
    )
    from tests.helpers import make_pt111_surface_config

    perturbed = pt4_td_atoms()
    perturbed.positions[0] += [0.012, -0.008, 0.006]
    # 1. Invalid mobile symbols for gas_cluster_adsorbate: must not rewrite perturbed positions.
    before_gas = perturbed.get_positions().copy()
    with pytest.raises(SCGOValidationError, match="Mobile symbols mismatch"):
        validate_structure_for_system_type(
            perturbed,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt", "Pt", "Pt"], adsorbate_symbols=["O"]
            ),
            validation=StructureValidationPolicy(
                target_point_group="Td", symmetry_tol=1e-3, symmetry_rmsd_max=0.05
            ),
            rewrite_point_group=True,
        )
    np.testing.assert_array_equal(perturbed.get_positions(), before_gas)

    # 2. Invalid slab prefix on surface_cluster: must not rewrite positions.
    cfg = make_pt111_surface_config(size=(2, 2, 1), vacuum=8.0)
    bad_slab = cfg.slab.copy()
    bad_slab.symbols[0] = "Au"
    combined = bad_slab + perturbed.copy()
    before_surf = combined.get_positions().copy()
    with pytest.raises(SCGOValidationError, match="Slab-first ordering contract"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_cluster",
            surface_config=cfg,
            validation=StructureValidationPolicy(
                target_point_group="Td", symmetry_tol=1e-3, symmetry_rmsd_max=0.05
            ),
            rewrite_point_group=True,
        )
    np.testing.assert_array_equal(combined.get_positions(), before_surf)
