"""Tests for steric deficit scoring and blmin table caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from scgo.initialization.steric_scoring import (
    _STERIC_BLMIN_CACHE,
    _STERIC_BLMIN_CACHE_MAX,
    blmin_matrix,
    clear_steric_blmin_cache,
    get_blmin_distance,
)

pytestmark = pytest.mark.requires_cache_isolation


class TestBlminLookupAndMatrix:
    """Unit tests for get_blmin_distance and blmin_matrix."""

    def test_symmetric_lookup(self):
        blmin = {(78, 78): 2.0, (78, 79): 2.1, (79, 79): 2.2}
        assert get_blmin_distance(blmin, 78, 79) == pytest.approx(2.1)
        assert get_blmin_distance(blmin, 79, 78) == pytest.approx(2.1)

    def test_missing_pair_raises_key_error(self):
        with pytest.raises(KeyError):
            get_blmin_distance({(78, 78): 2.0}, 78, 8)

    def test_empty_arrays_return_empty_matrix(self):
        blmin = {(78, 78): 2.0}
        assert blmin_matrix([], blmin).shape == (0, 0)
        assert blmin_matrix([78], blmin, []).shape == (1, 0)
        assert blmin_matrix([], blmin, [78]).shape == (0, 1)

    def test_matrix_symmetric_and_cross(self):
        blmin = {(78, 78): 2.0, (78, 79): 2.1, (79, 79): 2.3}
        sym = blmin_matrix([78, 79, 78], blmin)
        assert sym.shape == (3, 3)
        assert np.allclose(sym, sym.T)
        assert sym[0, 0] == pytest.approx(2.0)
        assert sym[0, 1] == pytest.approx(2.1)
        assert sym[1, 1] == pytest.approx(2.3)

        cross = blmin_matrix([78, 79], blmin, [79])
        assert cross.shape == (2, 1)
        assert np.allclose(cross, [[2.1], [2.3]])


class TestStericCacheSafety:
    """Tests for cache invalidation on mutation, eviction, and thread safety."""

    def test_inplace_blmin_mutation_does_not_return_stale_value(self):
        blmin = {(78, 78): 2.0}
        assert blmin_matrix([78, 78], blmin)[0, 1] == pytest.approx(2.0)

        # Mutate the exact same dict object in place
        blmin[(78, 78)] = 3.0
        assert blmin_matrix([78, 78], blmin)[0, 1] == pytest.approx(3.0)

    def test_clear_cache_empties_entries(self):
        blmin = {(78, 78): 2.0}
        blmin_matrix([78, 78], blmin)
        assert len(_STERIC_BLMIN_CACHE) == 1
        clear_steric_blmin_cache()
        assert len(_STERIC_BLMIN_CACHE) == 0

    def test_concurrent_access_and_eviction_are_thread_safe(self):
        def _worker(idx: int) -> float:
            threshold = 1.5 + 0.01 * idx
            blmin = {
                (78, 78): threshold,
                (78, 79): threshold + 0.2,
                (79, 79): threshold,
            }
            mat = blmin_matrix([78, 79, 78], blmin)
            assert mat[0, 1] == pytest.approx(threshold + 0.2)
            assert mat[0, 2] == pytest.approx(threshold)
            return float(mat[0, 1])

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(_STERIC_BLMIN_CACHE_MAX * 2)))

        assert len(results) == _STERIC_BLMIN_CACHE_MAX * 2
        assert len(_STERIC_BLMIN_CACHE) <= _STERIC_BLMIN_CACHE_MAX
