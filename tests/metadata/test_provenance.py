"""Unit tests for ``scgo.metadata`` provenance, atoms tags, JSON encoder, and stamping."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from scgo.exceptions import SCGOFileError
from scgo.metadata.atoms import ensure_final_id, get_tag, pop_tags, set_tags
from scgo.metadata.db_stamp import log_readonly_db_error, stamp_db
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION, output_json_provenance
from scgo.metadata.run_dir import RunDirJSONEncoder, ensure_run_id


def test_output_json_provenance_and_encoder_types() -> None:
    """output_json_provenance returns schema/version fields; RunDirJSONEncoder handles ndarray, Atoms, dataclass."""

    @dataclass
    class _Sample:
        val: int

    prov = output_json_provenance()
    assert prov["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION == 4
    assert prov["scgo_version"] and prov["python_version"] and prov["created_at"]

    payload = {
        "arr": np.array([1.0, 2.0]),
        "atoms": Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
        "dc": _Sample(val=7),
    }
    encoded = json.loads(json.dumps(payload, cls=RunDirJSONEncoder))
    assert encoded["arr"] == [1.0, 2.0]
    assert encoded["dc"] == {"val": 7}
    assert encoded["atoms"] == {"present": True, "n_atoms": 2, "symbols": ["Pt", "Pt"]}


def test_pop_tags_ensure_final_id_and_ensure_run_id() -> None:
    """pop_tags strips from both info and key_value_pairs; ensure_final_id force_recompute updates ID."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    set_tags(atoms, custom_tag="hello", run_id="r1")
    atoms.info["custom_tag"] = "hello"
    pop_tags(atoms, "custom_tag")
    assert get_tag(atoms, "custom_tag") is None
    assert "custom_tag" not in atoms.info

    fid1 = ensure_final_id(atoms, energy=-5.0)
    atoms.positions[1, 0] = 3.2
    assert ensure_final_id(atoms, energy=-5.0) == fid1
    fid2 = ensure_final_id(atoms, energy=-5.0, force_recompute=True)
    assert fid2 != fid1

    assert ensure_run_id("run_explicit") == "run_explicit"
    assert ensure_run_id(None).startswith("run_")


def test_stamp_db_rejects_missing_file_and_log_readonly_db_error_escalates_wal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """stamp_db raises SCGOFileError without creating a file; WAL sidecar escalates log to WARNING."""
    missing = tmp_path / "does_not_exist.db"
    with pytest.raises(SCGOFileError, match="Cannot stamp missing database file"):
        stamp_db(missing)
    assert not missing.exists()

    import sqlite3

    wal_db = tmp_path / "wal.db"
    wal_db.write_bytes(b"")
    (tmp_path / "wal.db-wal").write_bytes(b"wal")
    test_log = logging.getLogger("test.readonly_wal")
    with caplog.at_level(logging.WARNING, logger="test.readonly_wal"):
        log_readonly_db_error(
            wal_db,
            "open",
            sqlite3.OperationalError("unable to open database file"),
            target_logger=test_log,
            fallback_level=logging.DEBUG,
        )
    assert any("wal" in r.getMessage().lower() for r in caplog.records)
