"""Orbit deduplication of adsorbate sites under cluster symmetry."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.cluster import Octahedron

from scgo.cluster_adsorbate.sites import (
    clear_surface_site_cache,
    compute_surface_site_candidates,
    count_site_candidates,
    dedupe_sites_by_point_group_orbits,
    get_or_compute_surface_site_candidates,
)

pytestmark = pytest.mark.requires_molsymm


@pytest.fixture(autouse=True)
def _clear_site_cache() -> None:
    clear_surface_site_cache()
    yield
    clear_surface_site_cache()


def test_octahedron_site_orbit_dedupe_reduces_count() -> None:
    atoms = Octahedron("Pt", 2)
    atoms.center()
    raw = compute_surface_site_candidates(atoms)
    raw_n = count_site_candidates(raw)
    assert raw_n > 0
    deduped = dedupe_sites_by_point_group_orbits(raw, atoms, tol=1e-2)
    assert count_site_candidates(deduped) < raw_n
    assert raw["vertex"], "Octahedron(Pt, 2) must expose vertex sites"
    # Six Oh vertices collapse to one orbit representative.
    assert len(raw["vertex"]) == 6
    assert len(deduped["vertex"]) == 1


def test_get_or_compute_skips_dedupe_unless_requested() -> None:
    atoms = Octahedron("Pt", 2)
    atoms.center()
    raw_n = count_site_candidates(compute_surface_site_candidates(atoms))
    default_n = count_site_candidates(get_or_compute_surface_site_candidates(atoms))
    assert default_n == raw_n
    deduped_n = count_site_candidates(
        get_or_compute_surface_site_candidates(
            atoms, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
        )
    )
    assert deduped_n < raw_n


def test_site_cache_distinguishes_heterometallic_species_when_deduping() -> None:
    """Identical positions with different species must not collide in orbit cache."""
    homo = Octahedron("Pt", 2)
    homo.center()
    hetero = homo.copy()
    hetero.symbols[0] = "Au"

    homo_sites = get_or_compute_surface_site_candidates(
        homo, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
    )
    hetero_sites = get_or_compute_surface_site_candidates(
        hetero, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
    )
    assert len(homo_sites["vertex"]) == 1
    assert len(hetero_sites["vertex"]) > len(homo_sites["vertex"])


def test_asymmetric_core_keeps_all_sites(rng) -> None:
    atoms = Atoms("Cu6", positions=rng.normal(size=(6, 3)))
    raw = compute_surface_site_candidates(atoms)
    deduped = dedupe_sites_by_point_group_orbits(raw, atoms, tol=1e-3)
    assert count_site_candidates(deduped) == count_site_candidates(raw)
