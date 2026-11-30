"""Point-group policy helpers (target parsing, subgroup rule, enforce mode)."""

from __future__ import annotations

from scgo.exceptions import SCGOValidationError
from scgo.system_types.policy import SystemType

# libmolsymm labels use no subscripts; accept common user spellings.
# Synonym pairs map to one canonical label so subgroup checks agree.
_PG_ALIASES: dict[str, str] = {
    "cinfv": "Cinfv",
    "dinfh": "Dinfh",
    "c∞v": "Cinfv",
    "d∞h": "Dinfh",
    "kh": "Kh",
    "c3i": "S6",
    "s2": "Ci",
    "c1h": "Cs",
    "c1v": "Cs",
}

# Axial families present under linear groups (molsymm omits many from subgroups).
_CINFV_SUBGROUPS: frozenset[str] = frozenset(
    {
        "C1",
        "Cs",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C8",
        "C2v",
        "C3v",
        "C4v",
        "C5v",
        "C6v",
        "C7v",
        "C8v",
        "Cinfv",
    }
)
_DINFH_SUBGROUPS: frozenset[str] = frozenset(
    {
        *_CINFV_SUBGROUPS,
        "Ci",
        "C2h",
        "C3h",
        "C4h",
        "C5h",
        "C6h",
        "D2",
        "D3",
        "D4",
        "D5",
        "D6",
        "D2h",
        "D3h",
        "D4h",
        "D5h",
        "D6h",
        "D2d",
        "D3d",
        "D4d",
        "D5d",
        "D6d",
        "S4",
        "S6",
        "S8",
        "Dinfh",
    }
)


def normalize_point_group(name: str | None) -> str | None:
    """Normalize a Schoenflies label for comparison with molsymm."""
    if name is None:
        return None
    text = str(name).strip()
    if not text:
        return None
    key = text.lower().replace("_", "").replace(" ", "")
    if key in _PG_ALIASES:
        return _PG_ALIASES[key]
    if len(key) == 1:
        return key.upper()
    head = key[0].upper()
    rest = key[1:]
    if rest[-1].isalpha():
        rest = rest[:-1] + rest[-1].lower()
    return head + rest


def _known_higher_group_contains(detected: str, required: str) -> bool:
    """True for infinite groups that contain ``required`` but omit it from subgroups."""
    if detected == "Kh":
        return True
    if detected == "Dinfh":
        return required in _DINFH_SUBGROUPS
    if detected == "Cinfv":
        return required in _CINFV_SUBGROUPS
    return False


def contains_required_point_group(
    detected: str,
    required: str,
    *,
    detected_subgroups: list[str] | None = None,
    use_known_higher_groups: bool = True,
) -> bool:
    """True if ``detected`` equals ``required`` or contains it as a subgroup.

    Uses molsymm's subgroup list when present. For ``Kh`` / ``Dinfh`` / ``Cinfv``,
    also accepts known finite subgroups those groups contain but molsymm may omit
    (unless ``use_known_higher_groups`` is False — assembly uses that to reject
    a linear ``Cinfv`` scaffold when the target is bent ``C2v``).
    """
    det = normalize_point_group(detected)
    req = normalize_point_group(required)
    if det is None or req is None:
        return False
    if det == req:
        return True
    if detected_subgroups is not None:
        normalized = {normalize_point_group(s) for s in detected_subgroups}
        if req in normalized:
            return True
    if not use_known_higher_groups:
        return False
    return _known_higher_group_contains(det, req)


def enforce_exact_symmetry(system_type: SystemType) -> bool:
    """Bare gas clusters keep exact point-group symmetry; slab/adsorbate may break."""
    return system_type == "gas_cluster"


def point_group_applies(system_type: SystemType) -> bool:
    """True for nanoparticle/core modes (exclude bare slab-search types)."""
    return system_type in (
        "gas_cluster",
        "surface_cluster",
        "gas_cluster_adsorbate",
        "surface_cluster_adsorbate",
    )


def require_point_group_label(name: str) -> str:
    """Validate and normalize a non-empty target point-group label."""
    out = normalize_point_group(name)
    if out is None:
        raise SCGOValidationError("target_point_group must be a non-empty string.")
    return out
