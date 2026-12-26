"""Fast EMT reference tests with stringent geometry and barrier assertions."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import LBFGS
from numpy.random import default_rng

from scgo.cluster_adsorbate import ClusterAdsorbateConfig, place_fragment_on_cluster
from scgo.cluster_adsorbate.placement import _pair_height_bounds
from scgo.initialization import create_initial_cluster
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.system_types import normalize_connectivity_factor
from scgo.ts_search.neb_interpolation import interpolate_path
from scgo.ts_search.transition_state import find_transition_state
from scgo.utils.helpers import perform_local_relaxation
from tests.constants import (
    EMT_PT2_BOND_ANG,
    PT4_EMT_BARRIER_EV,
)
from tests.helpers import (
    assert_nn_distances_in_band,
    assert_ts_result_valid,
    ts_band_is_barrierless_endpoint,
    ts_result_degraded_reason,
)
from tests.helpers import (
    oh_template as _oh_template,
)


def _pt3_triangle() -> Atoms:
    return Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
        ],
        pbc=False,
    )


def test_pt2_bond_length_at_emt_minimum() -> None:
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    atoms.calc = EMT()
    e0 = atoms.get_potential_energy()
    energy = perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.001, steps=40)
    final_bond = atoms.get_distance(0, 1)
    assert final_bond == pytest.approx(EMT_PT2_BOND_ANG, abs=0.02)
    assert energy < e0 - 0.1
    assert np.isfinite(energy)


def test_pt3_nn_distances_after_init(rng) -> None:
    atoms = create_initial_cluster(["Pt", "Pt", "Pt"], rng=rng)
    assert_nn_distances_in_band(atoms)


def test_oh_placement_height_within_bounds() -> None:
    core = _pt3_triangle()
    frag = _oh_template()
    cfg = ClusterAdsorbateConfig(max_placement_attempts=200)
    rng = default_rng(42)
    metadata: dict[str, str] = {}
    placed = place_fragment_on_cluster(
        core,
        frag,
        rng,
        cfg,
        anchor_index=0,
        bond_axis=(0, 1),
        placement_metadata=metadata,
    )
    assert placed is not None
    assert metadata.get("site_type") is not None
    h_min, h_max = _pair_height_bounds(
        "O", get_covalent_radius("O"), "Pt", normalize_connectivity_factor(1.2)
    )
    combined = core + placed
    o_idx = len(core)
    min_pt_o = min(combined.get_distance(o_idx, i) for i in range(len(core)))
    assert h_min - 0.15 <= min_pt_o <= h_max + 0.15


def _pt4_square_planar() -> Atoms:
    return Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [EMT_PT2_BOND_ANG, 0.0, 0.0],
            [EMT_PT2_BOND_ANG, EMT_PT2_BOND_ANG, 0.0],
            [0.0, EMT_PT2_BOND_ANG, 0.0],
        ],
        pbc=False,
    )


def _relax_emt_minimum(atoms: Atoms) -> Atoms:
    relaxed = atoms.copy()
    relaxed.calc = EMT()
    perform_local_relaxation(relaxed, EMT(), LBFGS, fmax=0.05, steps=120)
    return relaxed


@pytest.mark.slow
def test_pt4_isomerization_barrier_emt(pt4_tetrahedron, tmp_path) -> None:
    """Distinct relaxed Pt4 isomers have a positive isomerization barrier on EMT.

    EMT+NEB often reports the maximum along the path at an endpoint (no interior
    saddle image). We still require a positive barrier and sane endpoint ordering;
    interior-saddle checks apply only when ``status == 'success'``.
    """
    reactant = _relax_emt_minimum(pt4_tetrahedron)
    product = _relax_emt_minimum(_pt4_square_planar())
    e_react = reactant.get_potential_energy()
    e_prod = product.get_potential_energy()
    assert e_react != pytest.approx(e_prod, abs=5e-3), (
        "Endpoints must be distinct EMT minima to define an isomerization path"
    )

    output_dir = tmp_path / "pt4_ts"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = find_transition_state(
        reactant,
        product,
        calculator=EMT(),
        output_dir=str(output_dir),
        pair_id="pt4_tet_planar",
        n_images=9,
        fmax=0.05,
        neb_steps=400,
        climb=True,
        verbosity=0,
    )
    assert ts_result_degraded_reason(result) is None, (
        f"Pt4 EMT NEB degraded unexpectedly: {result.get('error')!r}"
    )
    assert result.get("status") == "success" or ts_band_is_barrierless_endpoint(
        result
    ), f"Pt4 EMT NEB failed without converging to a barrierless endpoint: {result!r}"
    assert_ts_result_valid(
        result,
        barrier_range=PT4_EMT_BARRIER_EV,
        require_interior_ts=(result.get("status") == "success"),
    )


@pytest.mark.slow
def test_misaligned_vs_aligned_neb_max_energy(h2_reactant, h2_product) -> None:
    """Permuted H2 product causes an atom-crossing clash unless endpoints are aligned."""
    calc = EMT()
    permuted_product = h2_product[[1, 0]]
    permuted_product.calc = EMT()
    aligned = interpolate_path(
        h2_reactant,
        permuted_product,
        n_images=5,
        method="linear",
        align_endpoints=True,
    )
    misaligned = interpolate_path(
        h2_reactant,
        permuted_product,
        n_images=5,
        method="linear",
        align_endpoints=False,
    )
    for img in aligned + misaligned:
        img.calc = calc

    def _max_energy(images: list[Atoms]) -> float:
        return max(img.get_potential_energy() for img in images)

    assert _max_energy(aligned) < _max_energy(misaligned) - 1.0
