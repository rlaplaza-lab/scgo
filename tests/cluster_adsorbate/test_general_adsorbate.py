"""Monatomic and polyatomic adsorbates (O, H, H2O) on Pt clusters."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.emt import EMT
from ase.constraints import FixBondLengths
from numpy.random import default_rng

from scgo import parse_composition_arg
from scgo.cluster_adsorbate import (
    ClusterAdsorbateConfig,
    attach_adsorbate_internal_geometry_constraints,
    place_fragment_on_cluster,
    relax_metal_cluster_with_adsorbate,
    validate_combined_cluster_structure,
)
from scgo.exceptions import SCGOValidationError
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    resolve_mobile_composition,
    validate_structure_for_system_type,
)
from scgo.utils.helpers import get_composition_counts


def _pt_triangle() -> Atoms:
    return Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [2.3, 0.0, 0.0],
            [1.15, 2.0, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_place_atomic_oxygen_pt3() -> None:
    core = _pt_triangle()
    o_tmpl = Atoms("O", positions=[[0.0, 0.0, 0.0]], cell=core.get_cell(), pbc=False)
    rng = default_rng(0)
    cfg = ClusterAdsorbateConfig(max_placement_attempts=250)
    frag = place_fragment_on_cluster(core, o_tmpl, rng, cfg, anchor_index=0)
    assert frag is not None
    assert len(frag) == 1
    assert np.all(np.isfinite(frag.get_positions()))
    assert frag.get_chemical_symbols() == ["O"]
    ok, err = validate_combined_cluster_structure(core + frag)
    assert ok, err


def test_place_atomic_hydrogen_pt3() -> None:
    core = _pt_triangle()
    h_tmpl = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=core.get_cell(), pbc=False)
    rng = default_rng(1)
    cfg = ClusterAdsorbateConfig(max_placement_attempts=250)
    frag = place_fragment_on_cluster(core, h_tmpl, rng, cfg, anchor_index=0)
    assert frag is not None
    assert len(frag) == 1
    assert np.all(np.isfinite(frag.get_positions()))
    assert frag.get_chemical_symbols() == ["H"]
    ok, err = validate_combined_cluster_structure(core + frag)
    assert ok, err


def test_place_water_pt3() -> None:
    core = _pt_triangle()
    h2o = molecule("H2O")
    rng = default_rng(2)
    cfg = ClusterAdsorbateConfig(max_placement_attempts=400)
    frag = place_fragment_on_cluster(
        core, h2o, rng, cfg, anchor_index=0, bond_axis=None
    )
    assert frag is not None
    assert len(frag) == 3
    assert np.all(np.isfinite(frag.get_positions()))
    assert frag.get_chemical_symbols() == ["O", "H", "H"]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert frag.get_distance(i, j) == pytest.approx(
            h2o.get_distance(i, j), abs=1e-6
        )
    ok, err = validate_combined_cluster_structure(core + frag)
    assert ok, err


def test_relax_water_connected_structure_emt() -> None:
    core = _pt_triangle()
    h2o = molecule("H2O")

    # O above the triangle, hydrogens pointing away so every pair stays
    # outside the 0.7 steric floor and O stays inside the Pt–O cutoff.
    o_pos = np.array([1.15, 0.67, 1.80])
    rel = h2o.get_positions() - h2o.get_positions()[0]
    rel[:, 2] *= -1.0
    pre = Atoms(
        symbols=h2o.get_chemical_symbols(),
        positions=rel + o_pos,
        cell=core.get_cell(),
        pbc=False,
    )

    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        h2o,
        preplaced=pre,
        config=ClusterAdsorbateConfig(cell_margin=10.0),
        anchor_index=0,
        bond_axis=None,
        bond_pairs=(),
        fix_core=True,
        fmax=0.25,
        # EMT can desorb unconstrained H2O in a few steps; zero steps still exercises
        # post-relax validation on the minimized-energy bookkeeping path.
        steps=0,
    )
    assert np.isfinite(info["final_energy"])
    assert len(relaxed) == 6
    assert info["structure_ok_initial"] is True
    assert info["structure_ok_final"] is True
    assert info["bond_lengths"] == {}
    assert info["n_frag"] == 3
    assert "output_provenance" not in info
    assert info["formula"] == "H2OPt3"


def test_attach_fix_bond_lengths_rejects_duplicate() -> None:
    from scgo.cluster_adsorbate import attach_fix_bond_lengths

    a = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=False)
    with pytest.raises(SCGOValidationError, match="duplicate"):
        attach_fix_bond_lengths(a, [(0, 1), (1, 0)])


def test_gas_adsorbate_subgraph_integrity_optional_flag() -> None:
    atoms = Atoms(
        symbols=["Pt", "Pt", "O", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, 0.0, 1.5],  # O (connected to core)
            [3.4, 0.0, 1.5],  # H (disconnected from O under O-H threshold)
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    adsorbate_definition = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    with pytest.raises(SCGOValidationError, match="fragment integrity check failed"):
        validate_structure_for_system_type(
            atoms,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=adsorbate_definition,
            validation=StructureValidationPolicy(
                enforce_adsorbate_subgraph_integrity=True
            ),
        )

    validate_structure_for_system_type(
        atoms,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(
            enforce_adsorbate_subgraph_integrity=False
        ),
    )


def test_gas_adsorbate_subgraph_integrity_rejects_cross_fragment_bonding() -> None:
    atoms = Atoms(
        symbols=["Pt", "Pt", "O", "H", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, 0.0, 1.5],  # O in OH fragment
            [1.2, 0.0, 2.46],  # H in OH fragment (O-H ~= 0.96 A)
            [2.0, 0.0, 1.5],  # separate H fragment but bonded to O (unwanted HOH)
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    adsorbate_definition = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H", "H"],
        adsorbate_fragment_lengths=[2, 1],
    )

    with pytest.raises(SCGOValidationError, match="fragment 0 bonded to fragment 1"):
        validate_structure_for_system_type(
            atoms,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=adsorbate_definition,
            validation=StructureValidationPolicy(
                enforce_adsorbate_subgraph_integrity=True
            ),
        )


def test_gas_adsorbate_subgraph_integrity_allows_cross_fragment_bonding_when_disabled() -> (
    None
):
    atoms = Atoms(
        symbols=["Pt", "Pt", "O", "H", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, 0.0, 1.5],
            [1.2, 0.0, 2.46],
            [2.0, 0.0, 1.5],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    adsorbate_definition = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H", "H"],
        adsorbate_fragment_lengths=[2, 1],
    )

    validate_structure_for_system_type(
        atoms,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(
            enforce_adsorbate_subgraph_integrity=False
        ),
    )


def test_attach_adsorbate_internal_geometry_constraints_freezes_bonds() -> None:
    atoms = Atoms(
        symbols=["Pt", "Pt", "O", "H", "O", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, 0.0, 1.4],
            [1.2, 0.0, 2.3],
            [3.4, 0.0, 1.4],
            [3.4, 0.0, 2.3],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    adsorbate_definition = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    attach_adsorbate_internal_geometry_constraints(
        atoms,
        n_slab=0,
        adsorbate_definition=adsorbate_definition,
    )
    # A single FixBondLengths holds every intra-fragment pair (one pair per OH).
    assert len(atoms.constraints) == 1
    constraint = atoms.constraints[0]
    assert isinstance(constraint, FixBondLengths)
    pairs = {tuple(sorted(int(x) for x in pair)) for pair in constraint.pairs}
    assert pairs == {(2, 3), (4, 5)}


def test_build_adsorbate_definition_allows_shared_oxygen_in_core_and_adsorbate() -> (
    None
):
    """Oxide nanoparticle cores may contain O while adsorbates also include O."""
    from ase import Atoms

    from scgo.system_types import build_adsorbate_definition_from_inputs

    core = ["Ru", "W", "O", "O"]
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])

    ads_def, _fragments, full = build_adsorbate_definition_from_inputs(
        system_type="gas_cluster_adsorbate",
        composition=core,
        adsorbates=oh,
        context="test",
    )

    assert ads_def is not None
    assert ads_def.core_symbols == core
    assert ads_def.adsorbate_symbols == ["O", "H"]
    assert full == core + ["O", "H"]


@pytest.mark.parametrize(
    "composition",
    [
        ["Ru"] * 9 + ["W", "W", "O", "O", "H"],
        ["Ru"] * 9 + ["W", "W", "O"],
    ],
)
def test_resolve_mobile_composition(composition: list[str]) -> None:
    core = ["Ru"] * 9 + ["W", "W", "O"]
    ads_def = AdsorbateDefinition(
        core_symbols=core,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    assert resolve_mobile_composition(composition, ads_def)[0] == core + ["O", "H"]


def test_resolve_mobile_composition_does_not_mutate_input() -> None:
    """Reconciliation must not mutate the caller's adsorbate_definition."""
    ads_def = AdsorbateDefinition(
        core_symbols=["Ru"] * 10 + ["W", "O"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    before = copy.deepcopy(ads_def)
    parsed = parse_composition_arg("HO2Ru9W2")
    _, reconciled = resolve_mobile_composition(parsed, ads_def)
    assert ads_def is not before
    assert ads_def == before
    assert ads_def.core_symbols == ["Ru"] * 10 + ["W", "O"]
    assert ads_def.adsorbate_symbols == ["O", "H"]
    assert ads_def.adsorbate_fragment_lengths == [2]
    assert reconciled.core_symbols != ads_def.core_symbols
    assert get_composition_counts(reconciled.core_symbols) == get_composition_counts(
        ["Ru"] * 9 + ["W", "W", "O"]
    )


def test_resolve_mobile_composition_rejects_count_mismatch() -> None:
    ads_def = AdsorbateDefinition(
        core_symbols=["Ru"] * 10 + ["W", "O"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    composition = ["Ru"] * 9 + ["W", "W", "O", "O"]
    with pytest.raises(SCGOValidationError, match="got counts|expected"):
        resolve_mobile_composition(composition, ads_def, context="test")


def test_resolve_mobile_composition_reconciles_wrong_preset_core() -> None:
    """HO2Ru9W2 with stale Ru10WO preset core is reconciled to Ru9W2O + OH."""
    ads_def = AdsorbateDefinition(
        core_symbols=["Ru"] * 10 + ["W", "O"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    parsed = parse_composition_arg("HO2Ru9W2")
    expected_core = ["Ru"] * 9 + ["W", "W", "O"]
    result, reconciled = resolve_mobile_composition(parsed, ads_def)
    assert get_composition_counts(result) == get_composition_counts(parsed)
    assert get_composition_counts(reconciled.core_symbols) == get_composition_counts(
        expected_core
    )
    assert result[-2:] == ["O", "H"]


def test_ho2ru9w2_formula_resolves_with_matching_adsorbate_definition() -> None:
    """Campaign formula HO2Ru9W2 must match Ru9W2O core + OH adsorbate, not Ru10W1O."""
    core = ["Ru"] * 9 + ["W", "W", "O"]
    ads_def = AdsorbateDefinition(
        core_symbols=core,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    parsed = parse_composition_arg("HO2Ru9W2")
    assert resolve_mobile_composition(parsed, ads_def)[0] == core + ["O", "H"]


def test_parse_positive_fragment_lengths_strict_validation() -> None:
    from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths

    assert parse_positive_fragment_lengths([2, 1]) == [2, 1]
    assert parse_positive_fragment_lengths((np.int64(3), 2)) == [3, 2]

    for bad, match in (
        ("21", "sequence of positive ints"),
        (b"21", "sequence of positive ints"),
        ([], "must contain positive integers"),
        ([True], r"adsorbate_fragment_lengths\[0\] must be a positive int"),
        ([2, False], r"adsorbate_fragment_lengths\[1\] must be a positive int"),
        ([2, 0], r"adsorbate_fragment_lengths\[1\] must be > 0"),
        ([2, -1], r"adsorbate_fragment_lengths\[1\] must be > 0"),
        ([2, 1.5], r"adsorbate_fragment_lengths\[1\] must be a positive int"),
        (["2"], r"adsorbate_fragment_lengths\[0\] must be a positive int"),
    ):
        with pytest.raises(SCGOValidationError, match=match):
            parse_positive_fragment_lengths(bad)


@pytest.mark.parametrize(
    ("mol_name", "expected_rank"),
    [("CO2", 2), ("H2CO", 5), ("CH4", 9)],
)
def test_attach_adsorbate_internal_geometry_constraints_shake_convergence(
    mol_name: str, expected_rank: int, rng: np.random.Generator
) -> None:
    mol = molecule(mol_name)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=mol.get_chemical_symbols(),
        adsorbate_fragment_lengths=[len(mol)],
    )
    attach_adsorbate_internal_geometry_constraints(
        mol, n_slab=0, adsorbate_definition=ads_def
    )
    fbl = [c for c in mol.constraints if isinstance(c, FixBondLengths)]
    assert len(fbl) == 1
    pairs = [(int(i), int(j)) for i, j in fbl[0].pairs]
    assert len(pairs) == expected_rank

    pos = mol.get_positions()
    jac = np.zeros((len(pairs), 3 * len(mol)), dtype=float)
    for row, (i, j) in enumerate(pairs):
        u = pos[i] - pos[j]
        u /= np.linalg.norm(u)
        jac[row, 3 * i : 3 * i + 3] = u
        jac[row, 3 * j : 3 * j + 3] = -u
    assert int(np.linalg.matrix_rank(jac)) == expected_rank

    ref_dists = [float(np.linalg.norm(pos[i] - pos[j])) for i, j in pairs]
    perturbed = pos + rng.normal(0.0, 0.03, size=pos.shape)
    mol.set_positions(perturbed, apply_constraint=True)
    new_pos = mol.get_positions()
    for (i, j), d_ref in zip(pairs, ref_dists, strict=True):
        assert float(np.linalg.norm(new_pos[i] - new_pos[j])) == pytest.approx(
            d_ref, abs=1e-6
        )
