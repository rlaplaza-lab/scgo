"""Exact-gas GA smoke: packing cases retain point group under EMT search."""

from __future__ import annotations

import pytest
from ase.calculators.emt import EMT
from ase.db import connect

from scgo.algorithms import ga_go
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.constraints import PointGroupProjection
from scgo.symmetry.metadata import read_symmetry_tags
from scgo.symmetry.policy import contains_required_point_group
from scgo.utils.rng_helpers import ensure_rng
from tests.symmetry_fixtures import (
    SYMMETRY_GA_SMOKE_CASES,
    SYMMETRY_INIT_MEAN_RMSD_MIN,
    SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN,
    SYMMETRY_TEST_TOL,
    SymmetryClusterCase,
    case_ids,
    composition_list,
    mean_pairwise_kabsch_rmsd,
)

pytestmark = [pytest.mark.requires_molsymm, pytest.mark.slow]


@pytest.mark.parametrize(
    "case",
    SYMMETRY_GA_SMOKE_CASES,
    ids=case_ids(SYMMETRY_GA_SMOKE_CASES),
)
def test_exact_gas_ga_retains_point_group(case: SymmetryClusterCase, tmp_path) -> None:
    """Short EMT GA must keep the target PG and avoid DB constraint round-trips."""
    composition = composition_list(case)
    out = tmp_path / case.label
    out.mkdir()
    minima = ga_go(
        composition=composition,
        output_dir=str(out),
        rng=ensure_rng(20251129 + sum(ord(c) for c in case.label)),
        calculator=EMT(),
        niter=3,
        fmax=0.25,
        niter_local_relaxation=25,
        population_size=4,
        offspring_fraction=0.5,
        mutation_probability=0.5,
        n_jobs_population_init=1,
        n_jobs_offspring=1,
        vacuum=8.0,
        early_stopping_niter=0,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        use_adaptive_mutations=False,
    )
    assert minima, f"{case.label}: GA returned no minima"
    for _energy, atoms in minima:
        assert not any(isinstance(c, PointGroupProjection) for c in atoms.constraints)
        sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
        assert contains_required_point_group(
            sym.point_group,
            case.point_group,
            detected_subgroups=sym.subgroups,
        ), f"{case.label}: detected {sym.point_group!r} missing {case.point_group!r}"
        tags = read_symmetry_tags(atoms)
        assert tags.get("target_point_group") == case.point_group
        assert not tags.get("point_group_broken", False)

    # Population must not collapse to a single pose under PG constraints.
    if len(minima) >= 2:
        mean_rmsd = mean_pairwise_kabsch_rmsd([atoms for _e, atoms in minima])
        # Soft floor: EMT can converge near-copies; still forbid exact collapse.
        floor = (
            SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN
            if len(minima) < 4
            else min(SYMMETRY_INIT_MEAN_RMSD_MIN, 0.05)
        )
        assert mean_rmsd >= floor, (
            f"{case.label}: minima mean Kabsch RMSD {mean_rmsd:.4f} Å < {floor}; "
            "PG search lost geometric diversity"
        )

    db_path = next(out.glob("*.db"))
    # Round-trip every relaxed row through ASE DB (PG constraint must be absent).
    with connect(str(db_path)) as db:
        rows = list(db.select(relaxed=1))
        assert len(rows) >= 4
        for row in rows:
            atoms = row.toatoms()
            assert not any(
                isinstance(c, PointGroupProjection) for c in atoms.constraints
            )
