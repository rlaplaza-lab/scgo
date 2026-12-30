"""Shared autouse isolation for ``tests/surface/``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from scgo.cluster_adsorbate.sites import clear_surface_site_cache
from scgo.surface import clear_surface_caches


@pytest.fixture(autouse=True)
def _clear_surface_caches() -> Iterator[None]:
    """Isolate surface site, top-layer, and validation LRU caches per test."""
    clear_surface_site_cache()
    clear_surface_caches()
    yield
    clear_surface_site_cache()
    clear_surface_caches()
