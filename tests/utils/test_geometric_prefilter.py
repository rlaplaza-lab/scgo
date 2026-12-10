"""Tests for geometric clash prefilter caching and pair checks."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.utils import geometric_prefilter
from scgo.utils.geometric_prefilter import (
    _triu_cache,
    clear_blmin_threshold_cache,
    fails_fast_geometric_prefilter,
)


def test_blmin_mutation_does_not_return_stale_cache_result() -> None:
    clear_blmin_threshold_cache()
    clashing = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    blmin: dict[tuple[int, int], float] = {(78, 78): 2.0}

    assert fails_fast_geometric_prefilter(clashing, blmin) is True

    # Mutate the same dict in-place so (78, 78) is no longer constrained.
    blmin.pop((78, 78))
    blmin[(79, 79)] = 2.0
    assert fails_fast_geometric_prefilter(clashing, blmin) is False

    # Re-add (78, 78) -> clash must be detected again.
    blmin[(78, 78)] = 2.0
    assert fails_fast_geometric_prefilter(clashing, blmin) is True


def test_triu_cache_is_lazy_on_cache_hit(monkeypatch) -> None:
    geometric_prefilter._TRIU_CACHE.clear()
    calls = {"n": 0}
    real_triu = np.triu_indices

    def _counting_triu(n: int, k: int = 0):
        calls["n"] += 1
        return real_triu(n, k=k)

    monkeypatch.setattr(geometric_prefilter.np, "triu_indices", _counting_triu)

    first = _triu_cache(5)
    second = _triu_cache(5)
    assert calls["n"] == 1
    assert first is second
