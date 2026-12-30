"""Tests for OH placement and relaxation on small Pt clusters (EMT)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixBondLengths
from numpy.random import default_rng

from scgo.cluster_adsorbate import (
    ClusterAdsorbateConfig,
    attach_fix_bond_lengths,
    place_fragment_on_cluster,
    relax_metal_cluster_with_adsorbate,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc
from tests.helpers import assert_pt_o_distance_reasonable, oh_template, pt3_triangle

_OH_BOND = 0.96


def _pt_linear_dimer() -> Atoms:
    return Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
    )


def test_place_oh_succeeds_pt3_fixed_seed() -> None:
    core = pt3_triangle(2.3, cell=20.0, height=2.0)
    rng = default_rng(42)
    cfg = ClusterAdsorbateConfig(max_placement_attempts=200)
    oh = place_fragment_on_cluster(
        core, oh_template(), rng, cfg, anchor_index=0, bond_axis=(0, 1)
    )
    assert oh is not None
    assert oh.get_chemical_symbols() == ["O", "H"]
    assert oh.get_distance(0, 1) == pytest.approx(_OH_BOND, abs=1e-6)
    combined = concatenate_inherit_cell_pbc(core, oh)
    assert len(combined) == 5
    ok, err = validate_cluster_structure(
        combined, BLMIN_RATIO_DEFAULT, CONNECTIVITY_FACTOR
    )
    assert ok, err


def test_attach_fix_bond_lengths_on_oh() -> None:
    a = Atoms("OH", positions=[[0, 0, 0], [0.96, 0, 0]], cell=[10, 10, 10], pbc=False)
    attach_fix_bond_lengths(a, [(0, 1)])
    assert len(a.constraints) == 1
    assert isinstance(a.constraints[0], FixBondLengths)
    assert [tuple(int(x) for x in p) for p in a.constraints[0].pairs] == [(0, 1)]
    with pytest.raises(SCGOValidationError, match="two distinct atoms"):
        attach_fix_bond_lengths(a, [(0, 0)])
    with pytest.raises(SCGOValidationError, match="Invalid"):
        attach_fix_bond_lengths(a, [(0, 5)])


@pytest.mark.slow
def test_oh_relax_reports_connected_structure_emt() -> None:
    core = _pt_linear_dimer()
    d0 = _OH_BOND
    n = np.array([0.0, 0.0, 1.0])
    o_pos = np.array([1.15, 0.0, 1.55])
    h_pos = o_pos + d0 * n
    pre = Atoms(
        "OH", positions=np.vstack([o_pos, h_pos]), cell=core.get_cell(), pbc=False
    )

    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh_template(),
        preplaced=pre,
        anchor_index=0,
        bond_axis=(0, 1),
        bond_pairs=((0, 1),),
        fix_core=True,
        fmax=0.15,
        steps=120,
        config=ClusterAdsorbateConfig(cell_margin=8.0),
    )
    assert np.isfinite(info["final_energy"])
    assert info["structure_ok_initial"] is True
    assert info["structure_ok_final"] is True
    assert info["bond_lengths"][(0, 1)] == pytest.approx(_OH_BOND, abs=1e-6)
    # Provenance is flattened into ``info`` (no nested ``output_provenance``).
    assert "output_provenance" not in info
    assert info["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert info["calculator_class"] == "EMT"
    assert info["n_frag"] == 2
    assert_pt_o_distance_reasonable(relaxed, pt_idx=0, o_idx=2)


@pytest.mark.slow
def test_relax_metal_cluster_with_adsorbate_oh_placement_emt() -> None:
    core = pt3_triangle(2.3, cell=20.0, height=2.0)
    rng = default_rng(123)
    cfg = ClusterAdsorbateConfig(
        max_placement_attempts=300, height_min=0.85, height_max=2.0
    )
    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh_template(),
        rng=rng,
        config=cfg,
        anchor_index=0,
        bond_axis=(0, 1),
        bond_pairs=((0, 1),),
        fix_core=True,
        fmax=0.2,
        steps=100,
    )
    assert len(relaxed) == 5
    assert np.isfinite(info["final_energy"])
    assert info["structure_ok_initial"] is True
    assert info["structure_ok_final"] is True
    nearest_pt = min(range(len(core)), key=lambda idx: relaxed.get_distance(idx, 3))
    # Site-type-first sampling also exercises the 3-fold hollow of the frozen Pt3
    # triangle, where EMT relaxes Pt-O to ~2.41 A (still inside the 2.52 A cutoff).
    assert_pt_o_distance_reasonable(relaxed, pt_idx=nearest_pt, o_idx=3, hi=2.5)


def _periodic_pt_dimer() -> Atoms:
    return Atoms(
        "Pt2",
        positions=[[4.0, 6.0, 6.0], [6.3, 6.0, 6.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )


def test_relax_with_adsorbate_keeps_periodic_cell_and_pbc() -> None:
    """A periodic core must not be re-boxed into a gas-phase cubic cell."""
    core = _periodic_pt_dimer()
    cell_before = np.array(core.get_cell())
    pre = Atoms(
        "OH",
        positions=[[5.15, 6.0, 7.6], [5.15, 6.0, 7.6 + _OH_BOND]],
        cell=core.get_cell(),
        pbc=core.get_pbc(),
    )

    relaxed, _info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh_template(),
        preplaced=pre,
        anchor_index=0,
        bond_axis=(0, 1),
        fix_core=True,
        fmax=0.2,
        steps=0,
    )
    assert np.allclose(np.array(relaxed.get_cell()), cell_before)
    assert list(relaxed.pbc) == [True, True, True]


def test_relax_with_adsorbate_still_expands_gas_phase_cell() -> None:
    """Non-periodic cores keep the cubic bounding-box behaviour."""
    core = _pt_linear_dimer()
    pre = Atoms(
        "OH",
        positions=[[1.15, 0.0, 1.55], [1.15, 0.0, 1.55 + _OH_BOND]],
        cell=core.get_cell(),
        pbc=False,
    )
    cfg = ClusterAdsorbateConfig(cell_margin=8.0)

    relaxed, _info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh_template(),
        preplaced=pre,
        anchor_index=0,
        bond_axis=(0, 1),
        fix_core=True,
        fmax=0.2,
        steps=0,
        config=cfg,
    )
    assert not any(relaxed.pbc)
    lengths = relaxed.get_cell().lengths()
    assert np.allclose(lengths, lengths[0])
    assert not np.isclose(lengths[0], core.get_cell().lengths()[0])
    positions = relaxed.get_positions()
    span = float(np.max(positions.max(axis=0) - positions.min(axis=0)))
    assert lengths[0] == pytest.approx(span + 2.0 * cfg.cell_margin, abs=1e-6)


def test_preplaced_wrong_length_raises() -> None:
    core = _pt_linear_dimer()
    bad = Atoms("O", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False)
    with pytest.raises(SCGOValidationError, match="fragment_template"):
        relax_metal_cluster_with_adsorbate(
            core, EMT(), oh_template(), preplaced=bad, anchor_index=0, bond_axis=(0, 1)
        )


@pytest.mark.parametrize("bad_pair", [(-1, 0), (0, -1), (0, 2)])
def test_relax_rejects_out_of_range_fragment_bond_pairs(
    bad_pair: tuple[int, int],
) -> None:
    core = _pt_linear_dimer()
    pre = Atoms(
        "OH",
        positions=[[1.15, 0.0, 1.55], [1.15, 0.0, 1.55 + _OH_BOND]],
        cell=core.get_cell(),
        pbc=False,
    )
    with pytest.raises(SCGOValidationError, match="Invalid fragment-local bond pair"):
        relax_metal_cluster_with_adsorbate(
            core,
            EMT(),
            oh_template(),
            preplaced=pre,
            bond_pairs=(bad_pair,),
            steps=0,
        )


def test_relax_periodic_mic_validation_and_bond_lengths() -> None:
    """Periodic core+adsorbate straddling cell boundary validates and reports MIC bond."""
    core = Atoms(
        "Pt2",
        positions=[[0.1, 6.0, 6.0], [11.8 - 2.0, 6.0, 6.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    # Place Pt1 at x=9.8 (2.3 A from Pt0 across x=0/12 PBC), O at x=0.1, z=7.9
    # and H wrapped across x=0/12 to x=11.14 (MIC O-H = 0.96 A).
    pre = Atoms(
        "OH",
        positions=[[0.1, 6.0, 7.9], [11.14, 6.0, 7.9]],
        cell=core.get_cell(),
        pbc=True,
    )
    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh_template(),
        preplaced=pre,
        bond_pairs=((0, 1),),
        fix_core=True,
        steps=0,
    )
    assert len(relaxed) == 4
    assert info["structure_ok_initial"] is True
    assert info["structure_ok_final"] is True
    assert info["bond_lengths"][(0, 1)] == pytest.approx(_OH_BOND, abs=1e-6)
