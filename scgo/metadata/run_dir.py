"""Run-directory record (``metadata.json``) and run-id helpers."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from scgo.metadata.provenance import output_json_provenance
from scgo.utils.atomic_json import atomic_write_json
from scgo.utils.helpers import get_cluster_formula
from scgo.utils.logging import get_logger, log_info_v

logger = get_logger(__name__)

_run_id_lock = threading.Lock()
_last_run_id_us: int = 0
_RUN_ID_RE = re.compile(r"run_\d{8}_\d{6}_\d{6}", re.ASCII)


class RunDirJSONEncoder(json.JSONEncoder):
    """JSON encoder: ``type`` objects become their ``__name__`` (for params snapshots).

    NumPy scalars (``np.int64``, ``np.float64``, ...) are converted to their
    native Python equivalents so params snapshots stay serializable. Dataclass
    instances (e.g. :class:`~scgo.system_types.AdsorbateDefinition`) are expanded
    to plain dicts so they survive params archival.
    """

    def default(self, obj: Any) -> Any:
        if isinstance(obj, type):
            return obj.__name__
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Atoms):
            return {
                "present": True,
                "n_atoms": len(obj),
                "symbols": obj.get_chemical_symbols(),
            }
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
        return super().default(obj)


@dataclass
class RunDirRecord:
    """Per-run params/composition snapshot written to ``metadata.json``.

    ``path_key`` is the component-aware directory identity (see
    :func:`scgo.utils.output_paths.resolve_run_path_key`). The single run timestamp
    is the provenance header's ``created_at``; this record carries no timestamp.
    """

    run_id: str
    path_key: str | None = None
    composition: list[str] | None = None
    formula: str | None = None
    params: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert record to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunDirRecord:
        """Create record from a ``metadata.json`` payload.

        Raises:
            KeyError: when ``run_id`` or ``path_key`` is missing.
            TypeError: when ``data`` is not a mapping.
        """
        return cls(
            run_id=data["run_id"],
            path_key=data["path_key"],
            composition=data.get("composition"),
            formula=data.get("formula"),
            params=data.get("params"),
        )


def generate_run_id() -> str:
    """Generate a strictly monotonic timestamp-based run ID with microsecond granularity.

    Returns:
        Run ID in format: run_YYYYMMDD_HHMMSS_ffffff
    """
    global _last_run_id_us
    with _run_id_lock:
        now_us = time.time_ns() // 1_000
        if now_us <= _last_run_id_us:
            now_us = _last_run_id_us + 1
        _last_run_id_us = now_us
    seconds, microseconds = divmod(now_us, 1_000_000)
    dt = datetime.fromtimestamp(seconds, tz=UTC)
    return f"run_{dt.strftime('%Y%m%d_%H%M%S')}_{microseconds:06d}"


def ensure_run_id(run_id: str | None, verbosity: int = 0, logger=None) -> str:
    """Ensure a run_id exists, generating one if needed and logging if appropriate."""
    if run_id is None:
        run_id = generate_run_id()
        active_logger = get_logger(__name__) if logger is None else logger
        log_info_v(active_logger, "Generated run ID: %s", run_id, verbosity=verbosity)
    return run_id


def save_run_dir_record(
    run_dir: str,
    run_id: str,
    record: dict[str, Any] | None = None,
) -> None:
    """Save run directory record to ``metadata.json``.

    ``record`` should carry ``path_key`` (the component-aware directory
    identity); it is required for the record to be readable back via
    :func:`load_run_dir_record`.
    """
    os.makedirs(run_dir, exist_ok=True)

    composition = record.get("composition") if record else None
    formula = record.get("formula") if record else None
    if composition and not formula:
        formula = get_cluster_formula(composition)

    record_obj = RunDirRecord(
        run_id=run_id,
        path_key=record.get("path_key") if record else None,
        composition=composition,
        formula=formula,
        params=record.get("params") if record else None,
    )

    payload = {**output_json_provenance(), **record_obj.to_dict()}

    metadata_file = os.path.join(run_dir, "metadata.json")
    if os.path.isfile(metadata_file):
        try:
            with open(metadata_file, encoding="utf-8") as fh:
                existing = json.load(fh)
            if (
                isinstance(existing, dict)
                and existing.get("run_id") == run_id
                and isinstance(existing.get("created_at"), str)
                and existing["created_at"]
            ):
                payload["created_at"] = existing["created_at"]
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    atomic_write_json(
        metadata_file,
        payload,
        cls=RunDirJSONEncoder,
        tmp_prefix=".tmp_run_",
    )


def load_run_dir_record(run_dir: str) -> RunDirRecord | None:
    """Load run directory record from ``metadata.json``.

    Returns ``None`` only when the file is missing or is not parseable JSON.
    Schema violations (missing ``run_id`` / ``path_key``) propagate from
    :meth:`RunDirRecord.from_dict`.
    """
    metadata_file = os.path.join(run_dir, "metadata.json")
    try:
        with open(metadata_file, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as e:
        logger.warning("Failed to parse run dir record %s: %s", metadata_file, e)
        return None
    return RunDirRecord.from_dict(data)


def get_run_directories(base_output_dir: str | Path) -> list[str]:
    """Get sorted paths of canonically named ``run_*`` directories.

    Directories whose name does not parse as a run ID (see
    :func:`get_run_id_from_dir`) are ignored.
    """
    base_dir = str(base_output_dir)
    if not os.path.exists(base_dir):
        return []

    run_dirs = [
        os.path.join(base_dir, item)
        for item in os.listdir(base_dir)
        if (
            item.startswith("run_")
            and os.path.isdir(os.path.join(base_dir, item))
            and get_run_id_from_dir(item) is not None
        )
    ]

    return sorted(run_dirs)


def resolve_run_id_from_db_path(
    db_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> str | None:
    """Resolve GO run ID from a database path (``run_*`` parent directory when present).

    Returns ``None`` when no ``run_*`` parent directory segment is found (never uses
    the filename). Scans innermost-to-outermost, preferring canonical
    :func:`get_run_id_from_dir` matches before generic ``run_*`` directory names.
    Discovery emits the warning once via ``list_discovered_db_paths_with_run``.
    """
    parent_path = Path(db_path).resolve().parent
    if base_dir is not None:
        base_path = Path(base_dir).resolve()
        try:
            rel_parts = parent_path.relative_to(base_path).parts
        except ValueError:
            parts: tuple[str, ...] = parent_path.parts
        else:
            parts = (base_path.name, *rel_parts)
    else:
        parts = parent_path.parts

    fallback: str | None = None
    for part in reversed(parts):
        resolved = get_run_id_from_dir(part)
        if resolved is not None:
            return resolved
        if fallback is None and part.startswith("run_"):
            fallback = part

    return fallback


def get_run_id_from_dir(run_dir: str | Path) -> str | None:
    """Extract run ID from directory name, or None if it is not canonical."""
    dir_name = Path(run_dir).name
    return dir_name if _RUN_ID_RE.fullmatch(dir_name) else None
