"""Persist and restore cluster point-group tags on ASE Atoms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ase import Atoms

from scgo.metadata.atoms import get_tag, set_tags
from scgo.symmetry.policy import normalize_point_group

if TYPE_CHECKING:
    from scgo.symmetry.analyze import ClusterSymmetry

TAG_POINT_GROUP = "point_group"
TAG_POINT_GROUP_ORDER = "point_group_order"
TAG_SYMMETRY_NUMBER = "symmetry_number"
TAG_TARGET_POINT_GROUP = "target_point_group"
TAG_REPRESENTATIVES = "point_group_representatives_json"
TAG_POINT_GROUP_BROKEN = "point_group_broken"
TAG_POINT_GROUP_SUBGROUPS = "point_group_subgroups_json"


def encode_point_group_subgroups(subgroups: list[str] | tuple[str, ...] | str) -> str:
    """Encode subgroup names as a comma-separated XYZ-safe scalar.

    ASE extxyz nests ``key_value_pairs`` under ``_JSON``. A ``j:["C1", ...]``
    payload double-escapes quotes and fails ``json.loads`` on read-back. Plain
    comma-separated tokens round-trip cleanly.
    """
    if isinstance(subgroups, str):
        return subgroups
    return ",".join(str(s) for s in subgroups)


def decode_point_group_subgroups(value: Any) -> list[str]:
    """Decode subgroup tags written by :func:`encode_point_group_subgroups`.

    Accepts legacy JSON lists/tuples (from older DBs) as well as
    comma-separated strings.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [token for s in value if (token := str(s).strip())]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        return [token for part in text.split(",") if (token := part.strip())]
    token = str(value).strip()
    return [token] if token else []


def apply_symmetry_tags(
    atoms: Atoms,
    symmetry: ClusterSymmetry,
    *,
    target_point_group: str | None = None,
    broken: bool = False,
) -> None:
    """Write point-group metadata into ``atoms.info['key_value_pairs']``.

    When ``target_point_group`` is ``None``, any previous target tag is cleared.
    Subgroups are stored as a comma-separated string so ASE XYZ round-trips.
    """
    payload: dict[str, Any] = {
        TAG_POINT_GROUP: symmetry.point_group,
        TAG_POINT_GROUP_ORDER: int(symmetry.order),
        TAG_SYMMETRY_NUMBER: int(symmetry.symmetry_number),
        TAG_REPRESENTATIVES: list(symmetry.representative_indices),
        TAG_POINT_GROUP_SUBGROUPS: encode_point_group_subgroups(symmetry.subgroups),
        TAG_POINT_GROUP_BROKEN: bool(broken),
    }
    tgt = normalize_point_group(target_point_group)
    if tgt is not None:
        payload[TAG_TARGET_POINT_GROUP] = tgt
    set_tags(atoms, **payload)
    if tgt is None:
        tags = atoms.info.get("key_value_pairs")
        if isinstance(tags, dict):
            tags.pop(TAG_TARGET_POINT_GROUP, None)


SYMMETRY_TAG_KEYS: tuple[str, ...] = (
    TAG_POINT_GROUP,
    TAG_POINT_GROUP_ORDER,
    TAG_SYMMETRY_NUMBER,
    TAG_TARGET_POINT_GROUP,
    TAG_REPRESENTATIVES,
    TAG_POINT_GROUP_BROKEN,
    TAG_POINT_GROUP_SUBGROUPS,
)


def read_symmetry_tags(atoms: Atoms) -> dict[str, Any]:
    """Read symmetry-related tags; missing keys are omitted.

    ``point_group_subgroups_json`` is always returned as a ``list[str]``.
    """
    out: dict[str, Any] = {}
    for key in SYMMETRY_TAG_KEYS:
        val = get_tag(atoms, key, None)
        if val is not None:
            if key == TAG_POINT_GROUP_SUBGROUPS:
                out[key] = decode_point_group_subgroups(val)
            else:
                out[key] = val
    return out


def is_symmetry_broken(atoms: Atoms) -> bool:
    """Return True when the soft path marked point-group loss."""
    return bool(get_tag(atoms, TAG_POINT_GROUP_BROKEN, False))
