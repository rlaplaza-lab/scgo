"""Structure tags on ASE Atoms (single bag: ``key_value_pairs``).

All structure annotations go through this API. ASE persists
``atoms.info['key_value_pairs']`` into SQLite ``systems.key_value_pairs``.

Encoding (ASE requires scalars only):

- ``bool`` / ``int`` / ``float`` (incl. numpy scalars) stored as-is
- Non-primitive values (lists, dicts, etc.), ``str`` values starting with
  ``"j:"``, and strings rejected by ASE (such as ambiguous ``"0_1"``) are
  stored as ``"j:" + json.dumps(value)`` for lossless round-trips

:func:`get_tag` / :func:`get_tags` reverse ``"j:"`` encoding only.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.db.core import check as ase_check_kvp

from scgo.exceptions import SCGORuntimeError
from scgo.utils.cuda import is_cuda_oom_error
from scgo.utils.logging import TRACE, get_logger

logger = get_logger(__name__)

_TAGS_KEY = "key_value_pairs"
_JSON_PREFIX = "j:"
# Precision used when hashing geometry + energy into deterministic final_id.
_FINAL_ID_COORD_DECIMALS: int = 8
_FINAL_ID_ENERGY_SIGFIGS: int = 12
_FINAL_ID_ZERO_COORD: str = f"{0.0:.{_FINAL_ID_COORD_DECIMALS}f}"


def _tags_dict(atoms: Atoms) -> dict[str, Any]:
    tags = atoms.info.get(_TAGS_KEY)
    if not isinstance(tags, dict):
        tags = {}
        atoms.info[_TAGS_KEY] = tags
    return tags


def _coerce_numpy_scalar(value: Any) -> Any:
    """Convert numpy scalars to plain Python types ASE/JSON accept."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _json_default_numpy(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _encode_tag_value(key: str, value: Any) -> Any:
    """Coerce *value* to an ASE ``key_value_pairs``-compatible scalar."""
    value = _coerce_numpy_scalar(value)

    if isinstance(value, (bool, int)):
        ase_check_kvp({key: value})
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Tag {key!r} cannot store non-finite float value {value!r}."
            )
        ase_check_kvp({key: value})
        return value

    if isinstance(value, str):
        if value.startswith(_JSON_PREFIX):
            wrapped = f"{_JSON_PREFIX}{json.dumps(value, allow_nan=False)}"
            ase_check_kvp({key: wrapped})
            return wrapped
        try:
            ase_check_kvp({key: value})
            return value
        except ValueError:
            wrapped = f"{_JSON_PREFIX}{json.dumps(value, allow_nan=False)}"
            ase_check_kvp({key: wrapped})
            return wrapped

    wrapped = (
        f"{_JSON_PREFIX}"
        f"{json.dumps(value, allow_nan=False, default=_json_default_numpy)}"
    )
    ase_check_kvp({key: wrapped})
    return wrapped


def _decode_tag_value(value: Any) -> Any:
    """Reverse :func:`_encode_tag_value` for values read back from tags."""
    if isinstance(value, str) and value.startswith(_JSON_PREFIX):
        try:
            return json.loads(value[len(_JSON_PREFIX) :])
        except json.JSONDecodeError:
            return value
    return value


def set_tags(atoms: Atoms, **tags: Any) -> None:
    """Write structure tags into ``atoms.info['key_value_pairs']``.

    Values are coerced to ASE-compatible scalars (see module docstring).
    Keys whose value is ``None`` are skipped (not stored or cleared).
    """
    bag = _tags_dict(atoms)
    for key, value in tags.items():
        if value is None:
            continue
        bag[key] = _encode_tag_value(key, value)

    logger.log(TRACE, "Set tags on atoms: %s", list(tags.keys()))


def get_tag(atoms: Atoms, key: str, default: Any = None) -> Any:
    """Return one structure tag, or *default* if missing."""
    tags = atoms.info.get(_TAGS_KEY)
    if isinstance(tags, dict) and key in tags:
        return _decode_tag_value(tags[key])
    return default


def get_tags(atoms: Atoms) -> dict[str, Any]:
    """Return a shallow copy of all structure tags (decoded)."""
    tags = atoms.info.get(_TAGS_KEY)
    if isinstance(tags, dict):
        return {k: _decode_tag_value(v) for k, v in tags.items()}
    return {}


def pop_tags(atoms: Atoms, *keys: str) -> None:
    """Remove ``keys`` from both ``atoms.info`` and ``atoms.info['key_value_pairs']``."""
    kvp = atoms.info.get(_TAGS_KEY)
    kvp_dict = kvp if isinstance(kvp, dict) else None
    for key in keys:
        atoms.info.pop(key, None)
        if kvp_dict is not None:
            kvp_dict.pop(key, None)


def filter_by_tags(
    structures: list[Atoms],
    **filters: Any,
) -> list[Atoms]:
    """Return structures whose tags match all provided filters."""
    return [
        atoms
        for atoms in structures
        if all(get_tag(atoms, key) == value for key, value in filters.items())
    ]


def _format_rounded_coord(value: float) -> str:
    """Format a coordinate to ``_FINAL_ID_COORD_DECIMALS`` decimals, normalizing ``-0.0``."""
    formatted = f"{float(value):.{_FINAL_ID_COORD_DECIMALS}f}"
    return (
        _FINAL_ID_ZERO_COORD if formatted == f"-{_FINAL_ID_ZERO_COORD}" else formatted
    )


def _centered_positions_for_final_id(atoms: Atoms) -> np.ndarray:
    """Compute ``Atoms.center()`` positions directly on NumPy arrays."""
    pos = np.asarray(atoms.positions, dtype=np.float64)
    if len(pos) == 0:
        return pos
    raw_cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if not np.any(raw_cell):
        return pos - 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    cell = atoms.cell.complete()
    lengths = cell.lengths()
    translation = np.zeros(3, dtype=np.float64)
    for i in range(3):
        normal = np.cross(cell[i - 1], cell[i - 2])
        normal /= np.linalg.norm(normal)
        if float(normal @ cell[i]) < 0.0:
            normal *= -1.0
        proj = pos @ normal
        height = float(cell[i] @ normal)
        shf = 0.5 * (height - float(proj.max()) - float(proj.min()))
        cosphi = height / float(lengths[i])
        translation += (shf / cosphi) * cell[i] / float(lengths[i])
        if not np.any(raw_cell[i]):
            translation[i] -= 0.5
    return pos + translation


def compute_final_id(atoms: Atoms, energy: float | None) -> str:
    """Compute a deterministic identifier for a final structure.

    SHA256 over the centered copy's chemical symbols, positions rounded to 8
    decimal places, and the energy when one is given.
    """
    pos = _centered_positions_for_final_id(atoms)
    symbols = [chemical_symbols[int(z)] for z in atoms.numbers]
    pos_rounded = [[_format_rounded_coord(x) for x in triple] for triple in pos]

    parts = ["|".join(symbols)] + [";".join(p) for p in pos_rounded]
    if energy is not None:
        e_norm = 0.0 if float(energy) == 0.0 else float(energy)
        parts.append(f"E={e_norm:.{_FINAL_ID_ENERGY_SIGFIGS}e}")
    payload = "::".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ensure_final_id(
    atoms: Atoms,
    energy: float | None = None,
    *,
    force_recompute: bool = False,
) -> str:
    """Return stable ``final_id``, assigning the tag when missing.

    Relaxed DB rows and final-minima tagging use the same identifier so
    :func:`scgo.metadata.persist.mark_final_minima_in_db` can match by stored
    ``final_id``. Pass ``force_recompute=True`` when persisting a newly
    relaxed structure that may have inherited a parent's ``final_id`` tag.
    """
    if not force_recompute:
        existing = get_tag(atoms, "final_id")
        if existing:
            return str(existing)
    if energy is None:
        raw = get_tag(atoms, "raw_score")
        if raw is not None:
            energy = -float(raw)
        else:
            try:
                energy = float(atoms.get_potential_energy())
            except SCGORuntimeError:
                raise
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                if is_cuda_oom_error(exc):
                    raise
                energy = None
    if energy is not None and not math.isfinite(float(energy)):
        energy = None
    final_id = compute_final_id(atoms, energy)
    set_tags(atoms, final_id=final_id)
    return final_id
