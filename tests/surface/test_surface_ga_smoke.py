"""End-to-end smoke tests for adsorbate-on-slab GA (`ga_go` + `SurfaceSystemConfig`)."""

from __future__ import annotations

from ase.calculators.emt import EMT
from numpy.random import default_rng

from scgo.algorithms import ga_go
from scgo.database import get_connection
from scgo.metadata.atoms import get_tag
from tests.helpers import (
    MockRelaxer,
    assert_deposition_height_in_bounds,
    assert_minima_structurally_valid,
)


def _assert_surface_ga_result(
    minima,
    slab,
    surface_config,
    n_adsorbate: int,
) -> None:
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=len(slab) + n_adsorbate)
    _e, best = minima[0]
    n_slab = len(slab)
    assert len(best) == n_slab + n_adsorbate
    assert_deposition_height_in_bounds(
        best,
        slab,
        surface_config.adsorption_height_min,
        surface_config.adsorption_height_max,
        n_slab=n_slab,
        axis=surface_config.surface_normal_axis,
    )


def test_ga_go_surface_config_smoke_mock_relaxer(
    surface_config_pt111,
    minimal_ga_kwargs,
    tmp_path,
):
    """Minimal GA on a slab with MockRelaxer (placement geometry preserved)."""
    slab = surface_config_pt111.slab
    rng = default_rng(42)
    out = tmp_path / "surface_ga_smoke_mock"
    out.mkdir(parents=True, exist_ok=True)

    minima = ga_go(
        composition=["Pt", "Pt"],
        output_dir=str(out),
        calculator=EMT(),
        relaxer=MockRelaxer(max_steps=1),
        verbosity=0,
        rng=rng,
        system_type="surface_cluster",
        surface_config=surface_config_pt111,
        niter=1,
        population_size=3,
        niter_local_relaxation=20,
        batch_size=2,
        offspring_fraction=minimal_ga_kwargs["offspring_fraction"],
        early_stopping_niter=minimal_ga_kwargs.get("early_stopping_niter", 0),
        n_jobs_population_init=minimal_ga_kwargs.get("n_jobs_population_init", 1),
    )
    _assert_surface_ga_result(
        minima,
        slab,
        surface_config_pt111,
        n_adsorbate=2,
    )


class _PartiallyDisconnectingRelaxer:
    """Relaxer that disconnects exactly one adsorbate candidate across the run."""

    def __init__(self) -> None:
        self._disconnect_remaining = 1

    def relax_batch(self, batch):
        results = []
        for i, atoms in enumerate(batch):
            relaxed = atoms.copy()
            if (
                self._disconnect_remaining > 0
                and len(batch) > 1
                and i == len(batch) - 1
                and len(relaxed) >= 2
            ):
                pos = relaxed.get_positions()
                pos[-2:, 2] += 10.0
                relaxed.set_positions(pos)
                self._disconnect_remaining -= 1
            results.append((float(i) * 0.1, relaxed))
        return results


def test_ga_go_disconnected_rows_persist_but_are_ineligible(
    surface_config_pt111, tmp_path, rng
):
    out = tmp_path / "surface_ga_torchsim_disconnected_ineligible"
    out.mkdir(parents=True, exist_ok=True)

    minima = ga_go(
        composition=["Pt", "Pt"],
        output_dir=str(out),
        calculator=EMT(),
        relaxer=_PartiallyDisconnectingRelaxer(),
        niter=1,
        population_size=12,
        offspring_fraction=0.5,
        niter_local_relaxation=10,
        batch_size=2,
        verbosity=0,
        rng=rng,
        system_type="surface_cluster",
        surface_config=surface_config_pt111,
    )

    assert isinstance(minima, list)
    assert len(minima) >= 1
    for _energy, atoms in minima:
        assert bool(get_tag(atoms, "ga_eligible", default=False))

    with get_connection(str(out / "ga_go.db")) as da:
        rows = da.get_all_relaxed_candidates()
    assert rows
    assert any(not bool(get_tag(row, "ga_eligible", default=False)) for row in rows)
