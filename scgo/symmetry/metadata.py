"""Persist and restore cluster point-group tags on ASE Atoms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ase import Atoms

from scgo.metadata.atoms import get_tag, pop_tags, set_tags
from scgo.symmetry.policy import _is_valid_schoenflies_label, normalize_point_group


def _valid_point_group_or_none(value: Any) -> str | None:
    norm = normalize_point_group(value)
    return norm if norm is not None and _is_valid_schoenflies_label(norm) else None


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
    """Decode subgroup tags (comma-separated string or legacy JSON list/tuple)."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [token for item in value if (token := str(item).strip())]
    text = str(value).strip()
    if not text:
        return []
    return [token for part in text.split(",") if (token := part.strip())]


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
    norm_pg = _valid_point_group_or_none(symmetry.point_group)
    payload: dict[str, Any] = {
        TAG_POINT_GROUP_ORDER: int(symmetry.order),
        TAG_SYMMETRY_NUMBER: int(symmetry.symmetry_number),
        TAG_REPRESENTATIVES: list(symmetry.representative_indices),
        TAG_POINT_GROUP_SUBGROUPS: encode_point_group_subgroups(symmetry.subgroups),
        TAG_POINT_GROUP_BROKEN: bool(broken),
    }
    if norm_pg is not None:
        payload[TAG_POINT_GROUP] = norm_pg
    tgt = _valid_point_group_or_none(target_point_group)
    if tgt is not None:
        payload[TAG_TARGET_POINT_GROUP] = tgt
    set_tags(atoms, **payload)
    stale_keys = [
        k
        for k, val in ((TAG_POINT_GROUP, norm_pg), (TAG_TARGET_POINT_GROUP, tgt))
        if val is None
    ]
    if stale_keys:
        pop_tags(atoms, *stale_keys)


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
    """Read symmetry-related tags; missing keys and invalid point groups are omitted.

    ``point_group_subgroups_json`` is always returned as a ``list[str]``.
    """
    out: dict[str, Any] = {}
    for key in SYMMETRY_TAG_KEYS:
        val = get_tag(atoms, key, None)
        if val is not None:
            if key == TAG_POINT_GROUP_SUBGROUPS:
                out[key] = decode_point_group_subgroups(val)
            elif key == TAG_POINT_GROUP:
                norm_pg = _valid_point_group_or_none(val)
                if norm_pg is not None:
                    out[key] = norm_pg
            else:
                out[key] = val
    return out


def is_symmetry_broken(atoms: Atoms) -> bool:
    """Return True when the soft path marked point-group loss."""
    return bool(get_tag(atoms, TAG_POINT_GROUP_BROKEN, False))
