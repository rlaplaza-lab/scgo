"""Tests for run-directory metadata records and JSON serialization."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase.optimize import LBFGS

import scgo.metadata.run_dir as run_dir_mod
from scgo.metadata.run_dir import (
    RunDirJSONEncoder,
    get_run_id_from_dir,
    load_run_dir_record,
    resolve_run_id_from_db_path,
    save_run_dir_record,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(3), 3),
        (np.int32(7), 7),
        (np.float64(0.05), 0.05),
        (np.bool_(True), True),
    ],
)
def test_encoder_serializes_numpy_scalars(value: Any, expected: Any) -> None:
    dumped = json.dumps({"param": value}, cls=RunDirJSONEncoder)
    assert json.loads(dumped) == {"param": expected}


def test_encoder_serializes_type_objects() -> None:
    dumped = json.dumps({"optimizer": LBFGS}, cls=RunDirJSONEncoder)
    assert json.loads(dumped) == {"optimizer": "LBFGS"}


def test_save_run_dir_record_with_numpy_int_params(tmp_path: Path) -> None:
    run_dir = str(tmp_path / "run_20240101_000000_000000")
    record: dict[str, Any] = {
        "path_key": "Pt2",
        "composition": ["Pt", "Pt"],
        "params": {
            "n_atoms": np.int64(3),
            "fmax": np.float64(0.05),
            "seeds": [np.int64(1), np.int64(2)],
            "nested": {"n_trials": np.int32(4)},
        },
    }

    save_run_dir_record(run_dir, "run_20240101_000000_000000", record=record)

    metadata_file = os.path.join(run_dir, "metadata.json")
    assert os.path.exists(metadata_file)

    with open(metadata_file, encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["params"]["n_atoms"] == 3
    assert payload["params"]["fmax"] == pytest.approx(0.05)
    assert payload["params"]["seeds"] == [1, 2]
    assert payload["params"]["nested"]["n_trials"] == 4

    loaded = load_run_dir_record(run_dir)
    assert loaded is not None and loaded.params is not None
    assert loaded.params["n_atoms"] == 3


def test_get_run_id_from_dir_handles_trailing_slash() -> None:
    assert (
        get_run_id_from_dir("/tmp/out/run_20250124_143022_123456/")
        == "run_20250124_143022_123456"
    )
    assert get_run_id_from_dir("/tmp/out/not_a_run/") is None


def test_resolve_run_id_from_db_path_ignores_filename_and_prefers_canonical(
    tmp_path: Path,
) -> None:
    # Filename starting with run_ must never be mistaken for a run directory.
    db_file = tmp_path / "orphan" / "run_20250124_143022_123456.db"
    assert resolve_run_id_from_db_path(db_file, base_dir=tmp_path) is None

    # Innermost canonical run ID wins over an outer generic run_* directory.
    nested = (
        tmp_path / "run_wrapper" / "Pt3" / "run_20250124_143022_123456" / "ga_go.db"
    )
    assert (
        resolve_run_id_from_db_path(nested, base_dir=tmp_path)
        == "run_20250124_143022_123456"
    )

    # Canonical outer run ID beats an inner generic run_* subdir.
    inner_generic = tmp_path / "run_20250124_143022_123456" / "run_custom" / "ga_go.db"
    assert (
        resolve_run_id_from_db_path(inner_generic, base_dir=tmp_path)
        == "run_20250124_143022_123456"
    )

    # Innermost canonical wins when multiple canonical run IDs are nested.
    double_canonical = (
        tmp_path
        / "run_20240101_000000_000001"
        / "run_20250124_143022_123456"
        / "ga_go.db"
    )
    assert (
        resolve_run_id_from_db_path(double_canonical, base_dir=tmp_path)
        == "run_20250124_143022_123456"
    )

    # Symlinked base_dir resolves consistently with real db_path.
    real_root = tmp_path / "run_outer_fake" / "real_base"
    run_id = "run_20250124_143022_123456"
    real_db = real_root / run_id / "ga_go.db"
    real_db.parent.mkdir(parents=True)
    real_db.write_bytes(b"")
    link_base = tmp_path / "linked_base"
    link_base.symlink_to(real_root)
    assert resolve_run_id_from_db_path(real_db, base_dir=link_base) == run_id
    # Orphan DB directly under symlinked base_dir must NOT inherit outer run_* dir.
    orphan_db = real_root / "orphan.db"
    orphan_db.write_bytes(b"")
    assert resolve_run_id_from_db_path(orphan_db, base_dir=link_base) is None


def test_generate_run_id_strictly_monotonic_within_same_microsecond(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen_ns = 1_750_000_000_123_456_000
    monkeypatch.setattr(run_dir_mod.time, "time_ns", lambda: frozen_ns)
    monkeypatch.setattr(run_dir_mod, "_last_run_id_us", 0)

    ids = [run_dir_mod.generate_run_id() for _ in range(5)]
    assert len(set(ids)) == 5
    assert ids == sorted(ids)


def test_resolve_run_id_nested_under_run_base_dir_and_ascii_digits(
    tmp_path: Path,
) -> None:
    """Nested DB under a run_* base_dir resolves base_dir's run_id; non-ASCII digits rejected."""
    run_id = "run_20250124_143022_123456"
    run_base = tmp_path / run_id
    nested_db = run_base / "sub" / "ga_go.db"
    nested_db.parent.mkdir(parents=True)
    nested_db.write_bytes(b"")

    assert resolve_run_id_from_db_path(nested_db, base_dir=run_base) == run_id
    assert get_run_id_from_dir("run_٢٠٢٥٠١٢٤_١٤٣٠٢٢_١٢٣٤٥٦") is None


def test_save_run_dir_record_preserves_created_at_for_same_run_id(
    tmp_path: Path,
) -> None:
    """Re-saving metadata.json for the same run_id preserves the original created_at."""
    import json

    from scgo.metadata.run_dir import save_run_dir_record

    run_dir = tmp_path / "run_20250124_143022_123456"
    save_run_dir_record(
        str(run_dir),
        "run_20250124_143022_123456",
        record={"path_key": "Pt3", "composition": ["Pt", "Pt", "Pt"]},
    )
    meta_path = run_dir / "metadata.json"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    data["created_at"] = "2020-01-01T00:00:00Z"
    meta_path.write_text(json.dumps(data), encoding="utf-8")

    save_run_dir_record(
        str(run_dir),
        "run_20250124_143022_123456",
        record={"path_key": "Pt3", "composition": ["Pt", "Pt", "Pt"]},
    )
    updated = json.loads(meta_path.read_text(encoding="utf-8"))
    assert updated["created_at"] == "2020-01-01T00:00:00Z"
