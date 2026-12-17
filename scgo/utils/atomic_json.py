"""Atomic JSON / XYZ writes via a same-directory temporary file."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from typing import Any

from ase import Atoms
from ase.io import write as ase_write

from scgo.exceptions import SCGOFileError


def _process_umask() -> int:
    """Return the current process umask without modifying it when possible."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    umask = os.umask(0o022)
    os.umask(umask)
    return umask


def _target_file_mode(path: str) -> int:
    """Preserve existing file permissions, or apply the process umask to 0o666."""
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        return 0o666 & ~_process_umask()


def atomic_write_json(
    path: str,
    payload: dict[str, Any],
    *,
    cls: type[json.JSONEncoder] | None = None,
    tmp_prefix: str = ".tmp_",
) -> None:
    """Write JSON via a same-directory temp file then ``os.replace``.

    Raises :class:`~scgo.exceptions.SCGOFileError` on I/O failure.
    """
    directory = os.path.dirname(path) or "."
    tmp_path: str | None = None
    try:
        os.makedirs(directory, exist_ok=True)
        mode = _target_file_mode(path)
        fd, tmp_path = tempfile.mkstemp(
            prefix=tmp_prefix,
            suffix=".json",
            dir=directory,
        )
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            json.dump(payload, handle, indent=2, cls=cls)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        raise SCGOFileError(f"Failed to write JSON file {path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def atomic_write_xyz(path: str, atoms: Atoms, *, tmp_prefix: str = ".tmp_") -> None:
    """Write XYZ via a same-directory temp file then ``os.replace``."""
    directory = os.path.dirname(path) or "."
    tmp_path: str | None = None
    try:
        os.makedirs(directory, exist_ok=True)
        mode = _target_file_mode(path)
        fd, tmp_path = tempfile.mkstemp(
            prefix=tmp_prefix,
            suffix=".xyz",
            dir=directory,
        )
        os.close(fd)
        ase_write(tmp_path, atoms)
        with open(tmp_path, "rb") as handle:
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        raise SCGOFileError(f"Failed to write XYZ file {path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
