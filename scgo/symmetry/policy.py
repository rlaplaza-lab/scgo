"""Point-group policy helpers (target parsing, subgroup rule, enforce mode)."""

from __future__ import annotations

import atexit
import re
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any

from scgo.exceptions import SCGOValidationError

if TYPE_CHECKING:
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
# Higher-n axial groups remain available via explicit ``symmetry:<PG>``.
_AXIAL_N_CATALOG_MAX = 16
_EXCLUDED_FINITE_CATALOG: frozenset[str] = frozenset({"C1", "S2"})

INFINITE_POINT_GROUPS: frozenset[str] = frozenset({"Cinfv", "Dinfh", "Kh"})
_AXIAL_GROUP_RE = re.compile(r"^([CDS])([1-9]\d*)([hvd]?)$")
_PLATONIC_ORDER: dict[str, int] = {
    "C1": 1,
    "Cs": 2,
    "Ci": 2,
    "T": 12,
    "Td": 24,
    "Th": 24,
    "O": 24,
    "Oh": 48,
    "I": 60,
    "Ih": 120,
}


def _parse_axial_group(label: str) -> tuple[str, int, str] | None:
    """Parse canonical axial Schoenflies label into ``(family, n, suffix)``."""
    match = _AXIAL_GROUP_RE.fullmatch(label)
    if match is None:
        return None
    family = match.group(1)
    n = int(match.group(2))
    suffix = match.group(3)
    if family == "C" and n >= 1 and suffix in ("", "v", "h"):
        return family, n, suffix
    if family == "D" and n >= 2 and suffix in ("", "h", "d"):
        return family, n, suffix
    if family == "S" and n >= 2 and n % 2 == 0 and suffix == "":
        return family, n, suffix
    return None


def _is_valid_schoenflies_label(label: str) -> bool:
    """True if ``label`` is a syntactically valid canonical Schoenflies symbol."""
    if (
        label == "C1"
        or label in _SPECIAL_FINITE_GROUPS
        or label in _PLATONIC_FINITE_GROUPS
        or label in INFINITE_POINT_GROUPS
    ):
        return True
    return _parse_axial_group(label) is not None


def group_order_hint(point_group: str) -> int | None:
    """Best-effort finite order; ``None`` if unknown or infinite."""
    pg = require_point_group_label(point_group)
    if pg in INFINITE_POINT_GROUPS:
        return None
    if pg in _PLATONIC_ORDER:
        return _PLATONIC_ORDER[pg]
    parsed = _parse_axial_group(pg)
    if parsed is None:
        return None
    family, n_s, suffix = parsed
    if family == "C":
        return 2 * n_s if suffix in ("v", "h") else n_s
    if family == "D":
        return 4 * n_s if suffix in ("h", "d") else 2 * n_s
    if family == "S":
        return n_s
    return None


def normalize_point_group(name: str | None) -> str | None:
    """Normalize a Schoenflies label for comparison with molsymm."""
    if name is None:
        return None
    text = str(name).strip()
    if not text:
        return None
    key = text.lower().replace("_", "").replace(" ", "")
    if not key:
        return None
    if key in _PG_ALIASES:
        return _PG_ALIASES[key]
    if len(key) == 1:
        return key.upper()
    return key[0].upper() + key[1:]


def _known_higher_group_contains(detected: str, required: str) -> bool:
    """True for infinite groups that contain ``required`` but omit it from subgroups."""
    if detected == "Kh":
        return _is_valid_schoenflies_label(required)
    if detected == "Cinfv":
        if required in ("C1", "Cs", "Cinfv"):
            return True
        parsed = _parse_axial_group(required)
        return parsed is not None and parsed[0] == "C" and parsed[2] in ("", "v")
    if detected == "Dinfh":
        if required in ("C1", "Cs", "Ci", "Cinfv", "Dinfh"):
            return True
        return _parse_axial_group(required) is not None
    return False


def allow_linear_supergroup(n_atoms: int, target_pg: str) -> bool:
    """True when a linear supergroup (``Cinfv``/``Dinfh``/``Kh``) satisfies ``target_pg``."""
    return (
        int(n_atoms) == 2 or normalize_point_group(target_pg) in INFINITE_POINT_GROUPS
    )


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
    if not _is_valid_schoenflies_label(out):
        raise SCGOValidationError(
            f"Invalid Schoenflies point-group label: {name!r} (normalized to {out!r})."
        )
    return out


def resolve_active_point_group(target_point_group: str | None) -> str | None:
    """Validate ``target_point_group`` and return the active non-trivial PG or ``None``.

    Returns ``None`` when ``target_point_group`` is ``None`` or canonicalizes to
    ``"C1"``. Rejects empty/whitespace-only or invalid Schoenflies strings with
    :class:`~scgo.exceptions.SCGOValidationError`.
    """
    if target_point_group is None:
        return None
    canonical = require_point_group_label(target_point_group)
    return None if canonical == "C1" else canonical


@lru_cache(maxsize=128)
def cached_wyckoff_positions(point_group: str) -> tuple[Any, ...]:
    """Return cached ``molsymm.wyckoff_positions(point_group)`` tuple."""
    import molsymm

    return tuple(molsymm.wyckoff_positions(point_group))


atexit.register(cached_wyckoff_positions.cache_clear)


def _axial_labels_for_n(n: int) -> list[str]:
    labels = [f"C{n}{suffix}" for suffix in ("", "h", "v")]
    labels.extend(f"D{n}{suffix}" for suffix in ("", "h", "d"))
    if n % 2 == 0:
        labels.append(f"S{n}")
    return labels


def iter_finite_point_groups() -> tuple[str, ...]:
    """Finite Schoenflies labels supported by SCGO / ``libmolsymm >= 3.3.0``.

    Platonic groups, ``Cs`` / ``Ci``, and axial families through ``n = 16``.
    Higher-n groups remain available via explicit ``symmetry:<PG>`` /
    ``build_wyckoff_cluster``. Excludes ``C1``, ``S2`` (alias of ``Ci``), and
    infinite groups.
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
            seen.add(label)
            accepted.append(label)

        for pg in (*_SPECIAL_FINITE_GROUPS, *_PLATONIC_FINITE_GROUPS):
            _add(pg)
        for n in range(2, _AXIAL_N_CATALOG_MAX + 1):
            for label in _axial_labels_for_n(n):
                _add(label)

        _FINITE_POINT_GROUPS_CACHE = tuple(accepted)
        return _FINITE_POINT_GROUPS_CACHE
