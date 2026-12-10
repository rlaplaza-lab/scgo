"""Tests for atomic JSON and XYZ write helpers."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read as ase_read

from scgo.utils import atomic_json
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz


def test_atomic_write_json_respects_umask_and_preserves_existing_mode(
    tmp_path: Path,
) -> None:
    target = tmp_path / "state.json"
    atomic_write_json(str(target), {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}

    expected_new_mode = 0o666 & ~atomic_json._process_umask()
    assert stat.S_IMODE(target.stat().st_mode) == expected_new_mode

    # Existing custom permissions (e.g. 0o640) must be preserved across rewrites.
    os.chmod(target, 0o640)
    atomic_write_json(str(target), {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2}
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_xyz_fsyncs_and_preserves_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cluster.xyz"
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    fsync_calls = {"count": 0}
    real_fsync = os.fsync

    def _counting_fsync(fd: int) -> None:
        fsync_calls["count"] += 1
        real_fsync(fd)

    monkeypatch.setattr(atomic_json.os, "fsync", _counting_fsync)

    atomic_write_xyz(str(target), atoms)
    assert fsync_calls["count"] >= 1
    loaded = ase_read(str(target))
    assert len(loaded) == 2

    os.chmod(target, 0o644)
    atomic_write_xyz(str(target), atoms)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_atomic_write_json_closes_fd_if_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_fds: list[int] = []
    real_close = os.close

    def _tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    def _failing_fdopen(fd: int, *args, **kwargs):
        raise OSError("simulated fdopen failure")

    monkeypatch.setattr(atomic_json.os, "fdopen", _failing_fdopen)
    monkeypatch.setattr(atomic_json.os, "close", _tracking_close)

    target = tmp_path / "fail.json"
    with pytest.raises(atomic_json.SCGOFileError, match="simulated fdopen failure"):
        atomic_write_json(str(target), {"a": 1})

    assert len(closed_fds) == 1
    # Temp file must have been cleaned up.
    assert list(tmp_path.iterdir()) == []
