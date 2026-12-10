"""Tests for atomic radius patching and caching."""

import logging

import numpy as np
import pytest
from ase.data import atomic_numbers, chemical_symbols, vdw_radii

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
from scgo.initialization.initializers import compute_cell_side


@pytest.fixture(autouse=True)
def _reset_radii_cache():
    clear_atomic_radii_cache()
    yield
    clear_atomic_radii_cache()


class TestAtomicRadii:
    def test_covalent_radius_known_element(self):
        assert get_covalent_radius("Pt") == pytest.approx(1.36)

    def test_vdw_radius_known_element(self):
        z = atomic_numbers["Pt"]
        assert get_vdw_radius("Pt") == pytest.approx(float(vdw_radii[z]))

    def test_vdw_radius_nan_element_is_finite(self):
        z = atomic_numbers["Co"]
        assert not np.isfinite(vdw_radii[z])
        r = get_vdw_radius("Co")
        assert np.isfinite(r)
        assert r > 0

    def test_vdw_radius_cached(self):
        first = get_vdw_radius("Co")
        second = get_vdw_radius("Co")
        assert first == second

    def test_patch_logged_once(self, caplog):
        with caplog.at_level(logging.INFO):
            for _ in range(5):
                get_vdw_radius("Co")
        co_messages = [r.message for r in caplog.records if "Co" in r.message]
        assert len(co_messages) == 1
        assert "interpolated" in co_messages[0]

    def test_unknown_element_raises(self):
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            get_vdw_radius("Xx")

    def test_compute_cell_side_uses_patched_vdw(self):
        side = compute_cell_side(["Pt", "Pt", "Pt", "Pt", "Co"], vacuum=10.0)
        assert np.isfinite(side)
        assert side > 0

    @pytest.mark.parametrize("symbol", ["Fm", "Md", "No", "Lr"])
    def test_vdw_radius_z100_to_103_uses_positive_covalent_fallback(self, symbol):
        """Z=100-103 must not linearly extrapolate into negative VdW radii."""
        r = get_vdw_radius(symbol)
        expected = get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE
        assert np.isfinite(r)
        assert r > 0
        assert r == pytest.approx(expected)

    @pytest.mark.parametrize("symbol", ["Rf", "Db", "Sg", "Fl", "Og"])
    def test_vdw_radius_superheavy_z_ge_104_uses_covalent_fallback(self, symbol):
        """Z>=104 (beyond ASE vdw_radii length) must fall back cleanly instead of IndexError."""
        r = get_vdw_radius(symbol)
        expected = get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE
        assert np.isfinite(r)
        assert r > 0
        assert r == pytest.approx(expected)

    def test_all_periodic_table_elements_have_positive_finite_radii(self):
        """Every element Z=1..118 resolves finite positive covalent and VdW radii."""
        for z in range(1, len(chemical_symbols)):
            sym = chemical_symbols[z]
            cov = get_covalent_radius(sym)
            vdw = get_vdw_radius(sym)
            assert np.isfinite(cov) and cov > 0, f"Invalid covalent radius for {sym}"
            assert np.isfinite(vdw) and vdw > 0, f"Invalid VdW radius for {sym}"

    @pytest.mark.parametrize("invalid_z", [-1, 0, len(chemical_symbols), 999])
    def test_get_covalent_radius_by_z_rejects_out_of_range(self, invalid_z):
        """Out-of-range atomic numbers raise SCGOValidationError (no negative indexing)."""
        with pytest.raises(SCGOValidationError, match="Invalid atomic number"):
            get_covalent_radius_by_z(invalid_z)

    def test_build_blmin_unknown_symbol_raises_validation_error(self):
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            build_blmin(["Pt", "Xx"])


def test_random_spherical_uses_get_covalent_radius_by_z(monkeypatch, rng):
    """Placement must resolve radii through gap-filled helpers, not raw ASE tables."""
    import importlib

    from scgo.initialization.atomic_radii import get_covalent_radius_by_z

    rs_mod = importlib.import_module("scgo.initialization.random_spherical")
    calls: list[int] = []
    real_by_z = get_covalent_radius_by_z

    def tracking_by_z(z: int) -> float:
        calls.append(int(z))
        return real_by_z(z)

    monkeypatch.setattr(rs_mod, "get_covalent_radius_by_z", tracking_by_z)

    atoms = rs_mod.random_spherical(
        composition=["Pt", "Pt", "Pt", "Au"],
        cell_side=20.0,
        rng=rng,
    )
    assert len(atoms) == 4
    assert calls, "expected placement path to call get_covalent_radius_by_z"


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
