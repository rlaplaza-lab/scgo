"""Tests for atomic radius patching, caching, and covalent connectivity cutoffs."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.data import atomic_numbers, chemical_symbols, vdw_alvarez, vdw_radii
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    VDW_COVALENT_FALLBACK_SCALE,
    build_blmin,
    build_blmin_from_zs,
    clear_atomic_radii_cache,
    get_covalent_radius,
    get_covalent_radius_by_z,
    get_vdw_radius,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.initialization.initializers import compute_cell_side

_FCC = ("Pt", "Cu", "Pd", "Ir", "Rh")


@pytest.fixture(autouse=True)
def _reset_radii_cache() -> Iterator[None]:
    clear_atomic_radii_cache()
    yield
    clear_atomic_radii_cache()


class TestAtomicRadii:
    def test_covalent_radius_known_element(self) -> None:
        assert get_covalent_radius("Pt") == pytest.approx(1.36)

    def test_vdw_radius_known_element(self) -> None:
        z = atomic_numbers["Pt"]
        assert get_vdw_radius("Pt") == pytest.approx(float(vdw_alvarez.vdw_radii[z]))

    def test_vdw_radius_nan_element_is_finite(self) -> None:
        z = atomic_numbers["Co"]
        assert not np.isfinite(vdw_radii[z])
        r = get_vdw_radius("Co")
        assert r == pytest.approx(float(vdw_alvarez.vdw_radii[z]))

    def test_vdw_radius_cached(self) -> None:
        first = get_vdw_radius("Co")
        second = get_vdw_radius("Co")
        assert first == second

    def test_patch_logged_once(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO):
            for _ in range(5):
                get_vdw_radius("Pm")
        pm_messages = [r.message for r in caplog.records if "Pm" in r.message]
        assert len(pm_messages) == 1
        assert "fallback" in pm_messages[0]

    def test_unknown_element_raises(self) -> None:
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            get_vdw_radius("Xx")

    def test_compute_cell_side_uses_patched_vdw(self) -> None:
        side = compute_cell_side(["Pt", "Pt", "Pt", "Pt", "Co"], vacuum=10.0)
        assert np.isfinite(side)
        assert side > 0

    @pytest.mark.parametrize("symbol", ["Fm", "Md", "No", "Lr"])
    def test_vdw_radius_z100_to_103_uses_positive_covalent_fallback(
        self, symbol: str
    ) -> None:
        """Z=100-103 resolve positive covalent-scaled VdW radii."""
        r = get_vdw_radius(symbol)
        expected = get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE
        assert np.isfinite(r)
        assert r > 0
        assert r == pytest.approx(expected)

    @pytest.mark.parametrize("symbol", ["Rf", "Db", "Sg", "Fl", "Og"])
    def test_vdw_radius_superheavy_z_ge_104_uses_covalent_fallback(
        self, symbol: str
    ) -> None:
        """Z>=104 (beyond ASE vdw_radii length) resolve covalent-scaled VdW radii."""
        r = get_vdw_radius(symbol)
        expected = get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE
        assert np.isfinite(r)
        assert r > 0
        assert r == pytest.approx(expected)

    def test_all_periodic_table_elements_have_positive_finite_radii(self) -> None:
        """Every element Z=1..118 resolves finite positive covalent and VdW radii."""
        for z in range(1, len(chemical_symbols)):
            sym = chemical_symbols[z]
            cov = get_covalent_radius(sym)
            vdw = get_vdw_radius(sym)
            assert np.isfinite(cov) and cov > 0, f"Invalid covalent radius for {sym}"
            assert np.isfinite(vdw) and vdw > 0, f"Invalid VdW radius for {sym}"

    @pytest.mark.parametrize("invalid_z", [-1, 0, len(chemical_symbols), 999])
    def test_get_covalent_radius_by_z_rejects_out_of_range(
        self, invalid_z: int
    ) -> None:
        """Out-of-range atomic numbers raise SCGOValidationError."""
        with pytest.raises(SCGOValidationError, match="Invalid atomic number"):
            get_covalent_radius_by_z(invalid_z)

    def test_build_blmin_unknown_symbol_raises_validation_error(self) -> None:
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            build_blmin(["Pt", "Xx"])


def test_random_spherical_uses_get_covalent_radius_by_z(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Placement resolves radii through gap-filled helpers rather than raw ASE tables."""
    ar_mod = importlib.import_module("scgo.initialization.atomic_radii")
    rs_mod = importlib.import_module("scgo.initialization.random_spherical")
    calls: list[str] = []
    real_by_sym = get_covalent_radius

    def tracking_by_sym(sym: str) -> float:
        calls.append(sym)
        return real_by_sym(sym)

    monkeypatch.setattr(ar_mod, "get_covalent_radius", tracking_by_sym)

    atoms = rs_mod.random_spherical(
        composition=["Pt", "Pt", "Pt", "Au"],
        cell_side=20.0,
        rng=rng,
    )
    assert len(atoms) == 4
    assert calls, "expected placement path to call gap-filled covalent radius helper"


def test_build_blmin_symmetric_pairs() -> None:
    blmin = build_blmin(["Pt", "O"], ratio=0.7)
    pt_z, o_z = 78, 8
    expected = (get_covalent_radius("Pt") + get_covalent_radius("O")) * 0.7
    assert abs(blmin[(pt_z, o_z)] - expected) < 1e-9
    assert abs(blmin[(o_z, pt_z)] - expected) < 1e-9


def test_build_blmin_from_zs_matches_symbols() -> None:
    from_zs = build_blmin_from_zs([78, 8], ratio=0.7)
    from_syms = build_blmin(["Pt", "O"], ratio=0.7)
    assert from_zs == from_syms


def _shells(symbol: str) -> tuple[float, float]:
    atoms = bulk(symbol, cubic=True).repeat((2, 2, 2))
    distances = atoms.get_all_distances(mic=True)[0]
    shells = np.unique(np.round(distances[distances > 1e-3], 5))
    return float(shells[0]), float(shells[1])


def _cutoff(symbol_i: str, symbol_j: str) -> float:
    return (get_covalent_radius(symbol_i) + get_covalent_radius(symbol_j)) * (
        CONNECTIVITY_FACTOR
    )


@pytest.mark.parametrize("symbol", _FCC)
def test_fcc_nearest_neighbor_bonded_and_second_shell_outside(symbol: str) -> None:
    nearest, second = _shells(symbol)
    cutoff = _cutoff(symbol, symbol)
    assert nearest <= cutoff
    assert second > cutoff


def test_aluminium_nearest_neighbor_is_bonded() -> None:
    nearest, _second = _shells("Al")
    assert nearest <= _cutoff("Al", "Al")


@pytest.mark.parametrize(
    ("symbol_i", "symbol_j", "reference"),
    [("O", "H", 0.97), ("H", "H", 0.74)],
)
def test_reference_bond_is_inside_cutoff(
    symbol_i: str, symbol_j: str, reference: float
) -> None:
    assert reference <= _cutoff(symbol_i, symbol_j)
