"""Tests for steric deficit scoring and blmin table caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from scgo.initialization import steric_scoring
from scgo.initialization.steric_scoring import (
    _STERIC_BLMIN_CACHE,
    _STERIC_BLMIN_CACHE_MAX,
    _blmin_matrix,
    clear_steric_blmin_cache,
    get_blmin_distance,
    steric_deficit,
    steric_deficit_two_sets,
)


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_steric_blmin_cache()
    yield
    clear_steric_blmin_cache()


class TestBlminLookupAndMatrix:
    """Unit tests for get_blmin_distance and _blmin_matrix."""

    def test_symmetric_lookup(self):
        blmin = {(78, 78): 2.0, (78, 79): 2.1, (79, 79): 2.2}
        assert get_blmin_distance(blmin, 78, 79) == pytest.approx(2.1)
        assert get_blmin_distance(blmin, 79, 78) == pytest.approx(2.1)

    def test_missing_pair_raises_key_error(self):
        with pytest.raises(KeyError):
            get_blmin_distance({(78, 78): 2.0}, 78, 8)

    def test_empty_arrays_return_empty_matrix(self):
        blmin = {(78, 78): 2.0}
        assert _blmin_matrix([], blmin).shape == (0, 0)
        assert _blmin_matrix([78], blmin, []).shape == (1, 0)
        assert _blmin_matrix([], blmin, [78]).shape == (0, 1)

    def test_matrix_symmetric_and_cross(self):
        blmin = {(78, 78): 2.0, (78, 79): 2.1, (79, 79): 2.3}
        sym = _blmin_matrix([78, 79, 78], blmin)
        assert sym.shape == (3, 3)
        assert np.allclose(sym, sym.T)
        assert sym[0, 0] == pytest.approx(2.0)
        assert sym[0, 1] == pytest.approx(2.1)
        assert sym[1, 1] == pytest.approx(2.3)

        cross = _blmin_matrix([78, 79], blmin, [79])
        assert cross.shape == (2, 1)
        assert np.allclose(cross, [[2.1], [2.3]])


class TestStericDeficit:
    """Tests for single-structure steric_deficit."""

    def test_empty_and_single_atom_return_zero(self):
        blmin = {(78, 78): 2.0}
        assert steric_deficit(np.empty((0, 3)), [], blmin) == 0.0
        assert steric_deficit([[0.0, 0.0, 0.0]], [78], blmin) == 0.0

    def test_single_element_no_clash_and_clash(self):
        blmin = {(78, 78): 2.0}
        ok_pos = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]])
        assert steric_deficit(ok_pos, [78, 78, 78], blmin) == 0.0

        clash_pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
        # Pairs: (0,1)=1.5 -> 0.5 deficit, (1,2)=1.5 -> 0.5 deficit, (0,2)=3.0 -> 0.0
        assert steric_deficit(clash_pos, [78, 78, 78], blmin) == pytest.approx(1.0)

    def test_multi_element_deficit_exact(self):
        blmin = {(78, 78): 2.0, (78, 79): 2.5, (79, 79): 3.0}
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        # (0,1) Pt-Au d=1.0 < 2.5 -> 1.5
        # (0,2) Pt-Au d=2.5 == 2.5 -> 0.0
        # (1,2) Au-Au d=1.5 < 3.0 -> 1.5
        assert steric_deficit(pos, [78, 79, 79], blmin) == pytest.approx(3.0)


class TestStericDeficitTwoSets:
    """Tests for two-set steric scoring and MIC/PBC behavior."""

    def test_empty_set_returns_zero_no_clash(self):
        blmin = {(78, 78): 2.0}
        assert steric_deficit_two_sets([], [], [[0, 0, 0]], [78], blmin) == (0.0, False)
        assert steric_deficit_two_sets([[0, 0, 0]], [78], [], [], blmin) == (0.0, False)

    def test_cartesian_clash_and_boundary(self):
        blmin = {(78, 79): 2.0}
        left = np.array([[0.0, 0.0, 0.0]])

        # Exactly at threshold -> no hard clash, zero deficit
        deficit, clash = steric_deficit_two_sets(
            left, [78], [[2.0, 0.0, 0.0]], [79], blmin
        )
        assert deficit == pytest.approx(0.0)
        assert clash is False

        # Inside threshold -> positive deficit and hard clash
        deficit, clash = steric_deficit_two_sets(
            left, [78], [[1.25, 0.0, 0.0]], [79], blmin
        )
        assert deficit == pytest.approx(0.75)
        assert clash is True

    def test_mic_pbc_detects_periodic_image_clash(self):
        blmin = {(78, 78): 2.5}
        cell = np.diag([10.0, 10.0, 10.0])
        left = np.array([[0.5, 5.0, 5.0]])
        right = np.array([[9.5, 5.0, 5.0]])  # Cartesian=9.0, MIC=1.0

        # Non-periodic: far apart
        deficit_no_pbc, clash_no_pbc = steric_deficit_two_sets(
            left, [78], right, [78], blmin, cell=cell, pbc=[False, False, False]
        )
        assert deficit_no_pbc == 0.0
        assert clash_no_pbc is False

        # Full PBC: periodic image distance is 1.0 -> deficit 1.5
        deficit_pbc, clash_pbc = steric_deficit_two_sets(
            left, [78], right, [78], blmin, cell=cell, pbc=[True, True, True]
        )
        assert deficit_pbc == pytest.approx(1.5)
        assert clash_pbc is True

        # Partial PBC only along x: still wraps along x
        deficit_px, clash_px = steric_deficit_two_sets(
            left, [78], right, [78], blmin, cell=cell, pbc=[True, False, False]
        )
        assert deficit_px == pytest.approx(1.5)
        assert clash_px is True


class TestStericCacheSafety:
    """Tests for cache invalidation on mutation, eviction, and thread safety."""

    def test_inplace_blmin_mutation_does_not_return_stale_value(self):
        blmin = {(78, 78): 2.0}
        pos = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
        assert steric_deficit(pos, [78, 78], blmin) == 0.0

        # Mutate the exact same dict object in place
        blmin[(78, 78)] = 3.0
        assert steric_deficit(pos, [78, 78], blmin) == pytest.approx(0.8)

    def test_clear_cache_empties_entries(self):
        blmin = {(78, 78): 2.0}
        steric_deficit([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [78, 78], blmin)
        assert len(_STERIC_BLMIN_CACHE) == 1
        clear_steric_blmin_cache()
        assert len(_STERIC_BLMIN_CACHE) == 0

    def test_concurrent_access_and_eviction_are_thread_safe(self):
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

        def _worker(idx: int) -> float:
            threshold = 1.5 + 0.01 * idx
            blmin = {
                (78, 78): threshold,
                (78, 79): threshold + 0.2,
                (79, 79): threshold,
            }
            val = steric_deficit(pos, [78, 79, 78], blmin)
            # (0,1)=1.0 vs t+0.2, (1,2)=1.0 vs t+0.2, (0,2)=2.0 vs t
            expected = 2.0 * max(threshold + 0.2 - 1.0, 0.0) + max(threshold - 2.0, 0.0)
            assert val == pytest.approx(expected)
            return val

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(_STERIC_BLMIN_CACHE_MAX * 2)))

        assert len(results) == _STERIC_BLMIN_CACHE_MAX * 2
        assert len(steric_scoring._STERIC_BLMIN_CACHE) <= _STERIC_BLMIN_CACHE_MAX
