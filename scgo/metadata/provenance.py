"""Shared provenance header for on-disk JSON artifacts.

``schema_version`` tracks the single output-JSON provenance header (currently 4).
This is distinct from the SQLite DB stamp ``schema_version`` in
:mod:`scgo.metadata.db_stamp`. All output-JSON artifacts (GO/TS/NEB metadata,
timing, and cluster-adsorbate provenance) share this one version; there are no
per-artifact schema-version keys.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import Any

from scgo._version import __version__ as SCGO_VERSION

OUTPUT_JSON_SCHEMA_VERSION = 4


def output_json_provenance(*, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return flat provenance fields merged into GO/TS/NEB JSON artifacts."""
    meta: dict[str, Any] = {
        "schema_version": OUTPUT_JSON_SCHEMA_VERSION,
        "scgo_version": str(SCGO_VERSION),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": sys.version.split()[0],
    }
    if extra:
        meta.update(extra)
    return meta
