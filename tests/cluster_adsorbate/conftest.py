"""Shared fixtures for cluster-adsorbate tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from scgo.cluster_adsorbate.sites import clear_surface_site_cache


@pytest.fixture(autouse=True)
def _clear_site_cache() -> Iterator[None]:
    clear_surface_site_cache()
    yield
    clear_surface_site_cache()
