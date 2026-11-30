"""Point-group policy helpers (target parsing, subgroup rule, enforce mode)."""

from __future__ import annotations

from threading import Lock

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

# Cached catalog of finite Schoenflies labels accepted by the installed molsymm.
_FINITE_POINT_GROUPS_CACHE: tuple[str, ...] | None = None
_FINITE_POINT_GROUPS_LOCK = Lock()

_PLATONIC_FINITE_GROUPS: tuple[str, ...] = (
    "T",
    "Td",
    "Th",
    "O",
    "Oh",
    "I",
    "Ih",
)
_SPECIAL_FINITE_GROUPS: tuple[str, ...] = ("Cs", "Ci")
# Default catalog caps axial order: higher-n groups remain usable via an
# explicit ``symmetry:Cn`` template request / ``build_wyckoff_cluster``.
_AXIAL_N_CATALOG_MAX = 16
# Aliases / trivial groups already covered elsewhere or excluded from templates.
_EXCLUDED_FINITE_CATALOG: frozenset[str] = frozenset({"C1", "S2"})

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


def _molsymm_accepts_point_group(point_group: str) -> bool:
    import molsymm

    try:
        molsymm.wyckoff_positions(point_group)
    except (RuntimeError, TypeError, ValueError):
        return False
    return True


def _axial_labels_for_n(n: int) -> list[str]:
    labels = [f"C{n}{suffix}" for suffix in ("", "h", "v")]
    labels.extend(f"D{n}{suffix}" for suffix in ("", "h", "d"))
    if n % 2 == 0:
        labels.append(f"S{n}")
    return labels


def iter_finite_point_groups() -> tuple[str, ...]:
    """Finite Schoenflies labels accepted by the installed molsymm.

    Platonic groups, ``Cs`` / ``Ci``, and axial families through ``n = 16``.
    Higher-n groups remain available via explicit ``symmetry:<PG>`` /
    ``build_wyckoff_cluster``. Excludes ``C1`` and infinite groups. Probed once
    per process.
    """
    global _FINITE_POINT_GROUPS_CACHE
    if _FINITE_POINT_GROUPS_CACHE is not None:
        return _FINITE_POINT_GROUPS_CACHE

    with _FINITE_POINT_GROUPS_LOCK:
        if _FINITE_POINT_GROUPS_CACHE is not None:
            return _FINITE_POINT_GROUPS_CACHE

        accepted: list[str] = []
        seen: set[str] = set()

        def _add(label: str) -> None:
            if label in _EXCLUDED_FINITE_CATALOG or label in seen:
                return
            if _molsymm_accepts_point_group(label):
                seen.add(label)
                accepted.append(label)

        for pg in (*_SPECIAL_FINITE_GROUPS, *_PLATONIC_FINITE_GROUPS):
            _add(pg)
        for n in range(1, _AXIAL_N_CATALOG_MAX + 1):
            for label in _axial_labels_for_n(n):
                _add(label)

        _FINITE_POINT_GROUPS_CACHE = tuple(accepted)
        return _FINITE_POINT_GROUPS_CACHE
