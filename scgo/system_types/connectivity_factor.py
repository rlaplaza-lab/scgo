"""Connectivity-factor specs: global float or per-element / per-pair multipliers.

Bonded means ``distance <= threshold``. The default global factor is
``CONNECTIVITY_FACTOR`` (1.2). Thresholds:

- float ``f``: ``(r_i + r_j) * f``
- element dict: ``r_i * f_i + r_j * f_j`` (missing symbols use ``CONNECTIVITY_FACTOR``)
- pair entry ``("Pt", "C")`` / ``"Pt-C"``: ``(r_i + r_j) * f_ij`` (order-independent)
- mixed dict: pair entries override the element-derived threshold
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

import numpy as np
from ase.data import chemical_symbols

from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.initialization_config import (
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)

# User-facing input: real scalar or element/pair mapping.
ConnectivityFactorInput: TypeAlias = int | float | Mapping[Any, float]  # noqa: UP040

# Canonical pair key after normalize: sorted chemical symbols.
PairKey: TypeAlias = tuple[str, str]  # noqa: UP040

SpecKind: TypeAlias = Literal["global", "element", "pair", "mixed"]  # noqa: UP040

_VALID_ELEMENT_SYMBOLS: frozenset[str] = frozenset(chemical_symbols[1:])


def _validate_element_symbol(symbol: str, *, context: str) -> str:
    if symbol not in _VALID_ELEMENT_SYMBOLS:
        raise SCGOValidationError(
            f"{context}: {symbol!r} is not a valid chemical element symbol "
            "(case-sensitive, e.g. 'Pt', 'C', 'O')."
        )
    return symbol


@dataclass(frozen=True)
class NormalizedConnectivityFactor:
    """Resolved connectivity multiplier used by bonded-pair checks.

    Exactly one of:

    - ``global_factor`` set (float input) and empty element/pair maps, or
    - ``global_factor`` is ``None`` and element and/or pair maps hold overrides
      (missing element symbols fall back to ``CONNECTIVITY_FACTOR``).

    Element/pair maps are stored as sorted tuples so the object is hashable
    (safe for frozen configs and cache keys).
    """

    global_factor: float | None
    element_items: tuple[tuple[str, float], ...]
    pair_items: tuple[tuple[PairKey, float], ...]
    _element_dict: dict[str, float] = field(init=False, repr=False, compare=False)
    _pair_dict: dict[PairKey, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        has_global = self.global_factor is not None
        has_overrides = bool(self.element_items or self.pair_items)
        if has_global == has_overrides:
            raise SCGOValidationError(
                "NormalizedConnectivityFactor requires either global_factor alone "
                "or element_items/pair_items with global_factor=None."
            )
        if has_global:
            validated = _validate_positive_factor("global_factor", self.global_factor)
            object.__setattr__(self, "global_factor", validated)
            object.__setattr__(self, "_element_dict", {})
            object.__setattr__(self, "_pair_dict", {})
            return

        element_dict: dict[str, float] = {}
        for el_entry in self.element_items:
            if not isinstance(el_entry, tuple) or len(el_entry) != 2:
                raise SCGOValidationError(
                    f"element_items entries must be (symbol, factor) pairs, got {el_entry!r}."
                )
            sym, raw_val = el_entry
            if not isinstance(sym, str):
                raise SCGOValidationError(
                    f"element_items key must be a chemical element symbol, got {sym!r}."
                )
            _validate_element_symbol(sym, context=f"element_items[{sym!r}]")
            val = _validate_positive_factor(f"element_items[{sym!r}]", raw_val)
            if sym in element_dict and element_dict[sym] != val:
                raise SCGOValidationError(
                    f"element_items has conflicting values for {sym!r}: "
                    f"{element_dict[sym]} vs {val}."
                )
            element_dict[sym] = val

        pair_dict: dict[PairKey, float] = {}
        for pair_entry in self.pair_items:
            if not isinstance(pair_entry, tuple) or len(pair_entry) != 2:
                raise SCGOValidationError(
                    f"pair_items entries must be ((sym_a, sym_b), factor) pairs, got {pair_entry!r}."
                )
            raw_pair, raw_val = pair_entry
            pair = _parse_pair_key(raw_pair)
            if pair is None or not isinstance(raw_pair, tuple):
                raise SCGOValidationError(
                    f"pair_items key must be a (sym_a, sym_b) tuple, got {raw_pair!r}."
                )
            _validate_element_symbol(pair[0], context=f"pair_items[{raw_pair!r}]")
            _validate_element_symbol(pair[1], context=f"pair_items[{raw_pair!r}]")
            val = _validate_positive_factor(f"pair_items[{raw_pair!r}]", raw_val)
            if pair in pair_dict and pair_dict[pair] != val:
                raise SCGOValidationError(
                    f"pair_items has conflicting values for pair {pair[0]}-{pair[1]}: "
                    f"{pair_dict[pair]} vs {val}."
                )
            pair_dict[pair] = val

        object.__setattr__(self, "element_items", tuple(sorted(element_dict.items())))
        object.__setattr__(self, "pair_items", tuple(sorted(pair_dict.items())))
        object.__setattr__(self, "_element_dict", element_dict)
        object.__setattr__(self, "_pair_dict", pair_dict)

    @classmethod
    def _from_validated(
        cls,
        *,
        global_factor: float | None,
        element_dict: dict[str, float],
        pair_dict: dict[PairKey, float],
    ) -> NormalizedConnectivityFactor:
        """Fast-path constructor when caller already validated elements/pairs."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "global_factor", global_factor)
        object.__setattr__(obj, "element_items", tuple(sorted(element_dict.items())))
        object.__setattr__(obj, "pair_items", tuple(sorted(pair_dict.items())))
        object.__setattr__(obj, "_element_dict", element_dict)
        object.__setattr__(obj, "_pair_dict", pair_dict)
        return obj

    def is_global(self) -> bool:
        return (
            self.global_factor is not None
            and not self.element_items
            and not self.pair_items
        )

    def kind(self) -> SpecKind:
        if self.is_global():
            return "global"
        has_el = bool(self.element_items)
        has_pair = bool(self.pair_items)
        if has_pair and has_el:
            return "mixed"
        if has_pair:
            return "pair"
        return "element"

    @property
    def element_factors(self) -> Mapping[str, float]:
        return MappingProxyType(self._element_dict)

    @property
    def pair_factors(self) -> Mapping[PairKey, float]:
        return MappingProxyType(self._pair_dict)


def _parse_pair_key(key: object) -> PairKey | None:
    """Return a sorted symbol pair, or ``None`` if ``key`` is not a pair key."""
    if isinstance(key, tuple) and len(key) == 2:
        a, b = key
        if isinstance(a, str) and isinstance(b, str) and a and b:
            return (a, b) if a <= b else (b, a)
        return None
    if isinstance(key, str) and "-" in key:
        parts = key.split("-")
        if len(parts) == 2 and parts[0] and parts[1]:
            a, b = parts[0], parts[1]
            return (a, b) if a <= b else (b, a)
    return None


def _validate_positive_factor(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SCGOValidationError(
            f"connectivity_factor {name} must be a positive number, got {value!r}"
        )
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as e:
        raise SCGOValidationError(
            f"connectivity_factor {name} must be a positive number, got {value!r}"
        ) from e
    if not np.isfinite(f) or f <= 0.0:
        raise SCGOValidationError(
            f"connectivity_factor {name} must be a positive finite number, got {f}"
        )
    return f


def normalize_connectivity_factor(
    spec: ConnectivityFactorInput | NormalizedConnectivityFactor | None,
    *,
    name: str = "connectivity_factor",
) -> NormalizedConnectivityFactor:
    """Validate and canonicalize a connectivity-factor spec.

    ``None`` becomes the module default global factor (``CONNECTIVITY_FACTOR``).
    """
    if isinstance(spec, NormalizedConnectivityFactor):
        return spec
    if spec is None:
        return NormalizedConnectivityFactor(
            global_factor=float(CONNECTIVITY_FACTOR),
            element_items=(),
            pair_items=(),
        )
    if isinstance(spec, (bool, np.bool_)):
        raise SCGOValidationError(
            f"{name} must be a float or a mapping, got {type(spec).__name__}"
        )
    if isinstance(spec, Real):
        f = _validate_positive_factor(name, spec)
        return NormalizedConnectivityFactor._from_validated(
            global_factor=f, element_dict={}, pair_dict={}
        )
    if not isinstance(spec, Mapping):
        raise SCGOValidationError(
            f"{name} must be a float or a mapping of element/pair multipliers, "
            f"got {type(spec).__name__}"
        )
    if len(spec) == 0:
        raise SCGOValidationError(f"{name} mapping must not be empty")

    element_factors: dict[str, float] = {}
    pair_factors: dict[PairKey, float] = {}
    for key, raw in spec.items():
        pair = _parse_pair_key(key)
        if pair is not None:
            _validate_element_symbol(pair[0], context=f"{name}[{key!r}]")
            _validate_element_symbol(pair[1], context=f"{name}[{key!r}]")
            val = _validate_positive_factor(f"{name}[{key!r}]", raw)
            if pair in pair_factors and pair_factors[pair] != val:
                raise SCGOValidationError(
                    f"{name} has conflicting values for pair {pair[0]}-{pair[1]}: "
                    f"{pair_factors[pair]} vs {val}"
                )
            pair_factors[pair] = val
            continue
        if isinstance(key, str) and key and "-" not in key:
            _validate_element_symbol(key, context=f"{name}[{key!r}]")
            element_factors[key] = _validate_positive_factor(f"{name}[{key!r}]", raw)
            continue
        raise SCGOValidationError(
            f"{name} key {key!r} must be an element symbol (e.g. 'Pt') or a "
            "pair ('Pt-C' or ('Pt', 'C'))"
        )
    return NormalizedConnectivityFactor._from_validated(
        global_factor=None,
        element_dict=element_factors,
        pair_dict=pair_factors,
    )


def _element_scales_array(
    symbols: Sequence[str], spec: NormalizedConnectivityFactor
) -> np.ndarray:
    """Per-atom element scales (length ``len(symbols)``)."""
    if spec.global_factor is not None:
        return np.full(len(symbols), float(spec.global_factor), dtype=float)
    lookup = spec._element_dict
    default = float(CONNECTIVITY_FACTOR)
    return np.array([float(lookup.get(s, default)) for s in symbols], dtype=float)


def pair_bond_threshold(
    r_i: float,
    r_j: float,
    sym_i: str,
    sym_j: str,
    spec: NormalizedConnectivityFactor,
) -> float:
    """Bond distance threshold for one atom pair under ``spec``."""
    pair: PairKey = (sym_i, sym_j) if sym_i <= sym_j else (sym_j, sym_i)
    pair_map = spec._pair_dict
    if pair in pair_map:
        return (r_i + r_j) * float(pair_map[pair])
    if spec.global_factor is not None:
        return (r_i + r_j) * float(spec.global_factor)
    el_map = spec._element_dict
    f_i = float(el_map.get(sym_i, CONNECTIVITY_FACTOR))
    f_j = float(el_map.get(sym_j, CONNECTIVITY_FACTOR))
    return r_i * f_i + r_j * f_j


def bond_threshold_matrix(
    radii: np.ndarray,
    symbols: Sequence[str],
    spec: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Return an ``(n, n)`` matrix of pair bond thresholds (zero diagonal)."""
    thresh = bond_threshold_cross_matrix(radii, symbols, radii, symbols, spec)
    if thresh.size:
        np.fill_diagonal(thresh, 0.0)
    return thresh


def _apply_pair_factor_overrides_to_1d(
    out: np.ndarray,
    radii_a: np.ndarray,
    radii_b: np.ndarray,
    symbols_a: Sequence[str],
    symbols_b: Sequence[str],
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    pair_map: Mapping[PairKey, float],
) -> None:
    """Override 1-D thresholds in-place for pairs listed in ``pair_map``."""
    if not pair_map or i_idx.size == 0:
        return
    sym_a_arr = np.asarray(symbols_a)
    sym_b_arr = np.asarray(symbols_b)
    sa = sym_a_arr[i_idx]
    sb = sym_b_arr[j_idx]
    for (a, b), factor in pair_map.items():
        if a == b:
            mask = (sa == a) & (sb == a)
        else:
            mask = ((sa == a) & (sb == b)) | ((sa == b) & (sb == a))
        if np.any(mask):
            out[mask] = (radii_a[i_idx[mask]] + radii_b[j_idx[mask]]) * float(factor)


def bond_thresholds_for_pairs(
    radii: np.ndarray,
    symbols: Sequence[str],
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    spec: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Thresholds for explicit ``(i, j)`` index arrays (vectorized by kind)."""
    return bond_thresholds_for_cross_pairs(
        radii, symbols, i_idx, radii, symbols, j_idx, spec
    )


def bond_threshold_cross_matrix(
    radii_a: np.ndarray,
    symbols_a: Sequence[str],
    radii_b: np.ndarray,
    symbols_b: Sequence[str],
    spec: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Return an ``(n_a, n_b)`` matrix of bond thresholds between two atom sets.

    Same specialization as :func:`bond_threshold_matrix`, without a zero diagonal
    (the two sets are disjoint).
    """
    n_a, n_b = len(radii_a), len(radii_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=float)

    kind = spec.kind()
    if kind == "global":
        return (radii_a[:, None] + radii_b[None, :]) * _require_global_factor(spec)

    scales_a = _element_scales_array(symbols_a, spec)
    scales_b = _element_scales_array(symbols_b, spec)
    thresh = radii_a[:, None] * scales_a[:, None] + radii_b[None, :] * scales_b[None, :]
    if kind in ("pair", "mixed") and spec._pair_dict:
        by_a: dict[str, list[int]] = {}
        by_b: dict[str, list[int]] = {}
        for i, sym in enumerate(symbols_a):
            by_a.setdefault(sym, []).append(i)
        for j, sym in enumerate(symbols_b):
            by_b.setdefault(sym, []).append(j)
        for (a, b), factor in spec._pair_dict.items():
            f = float(factor)
            for sym_left, sym_right in ((a, b), (b, a)) if a != b else ((a, b),):
                ia = by_a.get(sym_left)
                ib = by_b.get(sym_right)
                if not ia or not ib:
                    continue
                ia_arr = np.asarray(ia, dtype=int)
                ib_arr = np.asarray(ib, dtype=int)
                vals = (radii_a[ia_arr][:, None] + radii_b[ib_arr][None, :]) * f
                thresh[np.ix_(ia_arr, ib_arr)] = vals
    return thresh


def bond_thresholds_for_cross_pairs(
    radii_a: np.ndarray,
    symbols_a: Sequence[str],
    i_idx: np.ndarray,
    radii_b: np.ndarray,
    symbols_b: Sequence[str],
    j_idx: np.ndarray,
    spec: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Thresholds for explicit cross-set ``(i in A, j in B)`` index arrays."""
    if i_idx.size == 0:
        return np.empty(0, dtype=float)

    kind = spec.kind()
    if kind == "global":
        return (radii_a[i_idx] + radii_b[j_idx]) * _require_global_factor(spec)

    scales_a = _element_scales_array(symbols_a, spec)
    scales_b = _element_scales_array(symbols_b, spec)
    out = radii_a[i_idx] * scales_a[i_idx] + radii_b[j_idx] * scales_b[j_idx]
    if kind in ("pair", "mixed") and spec._pair_dict:
        _apply_pair_factor_overrides_to_1d(
            out,
            radii_a,
            radii_b,
            symbols_a,
            symbols_b,
            i_idx,
            j_idx,
            spec._pair_dict,
        )
    return out


def effective_clash_factor(requested: float) -> float:
    """Return ``requested``, or ``CLASH_HARD_CAP_FACTOR`` when that is larger."""
    return max(float(requested), float(CLASH_HARD_CAP_FACTOR))


def clash_threshold_matrix(radii: np.ndarray, min_distance_factor: float) -> np.ndarray:
    """Steric clash thresholds ``(r_i + r_j) * effective_clash_factor``."""
    factor = effective_clash_factor(min_distance_factor)
    return (radii[:, None] + radii[None, :]) * factor


def bond_thresholds_to_atom(
    neighbor_radii: np.ndarray,
    neighbor_symbols: Sequence[str],
    atom_radius: float,
    atom_symbol: str,
    spec: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Bond threshold between one atom and each neighbor under ``spec``.

    Uses the pair formula (global, per-element, or per-pair), not the largest
    multiplier in the spec.
    """
    n = len(neighbor_radii)
    if n == 0:
        return np.empty(0, dtype=float)
    return bond_thresholds_for_cross_pairs(
        np.asarray(neighbor_radii, dtype=float),
        list(neighbor_symbols),
        np.arange(n, dtype=int),
        np.asarray([float(atom_radius)], dtype=float),
        [str(atom_symbol)],
        np.zeros(n, dtype=int),
        spec,
    )


def _require_global_factor(spec: NormalizedConnectivityFactor) -> float:
    factor = spec.global_factor
    if factor is None:
        raise SCGOValidationError("Global connectivity spec is missing global_factor.")
    return float(factor)


def _scale_values(
    spec: NormalizedConnectivityFactor,
    symbols: Sequence[str] | None = None,
) -> list[float]:
    if spec.is_global():
        return [_require_global_factor(spec)]
    if symbols is None:
        values: list[float] = [float(v) for _, v in spec.element_items]
        values.extend(float(v) for _, v in spec.pair_items)
        values.append(float(CONNECTIVITY_FACTOR))
        return values

    counts: dict[str, int] = {}
    for raw in symbols:
        sym = str(raw)
        counts[sym] = counts.get(sym, 0) + 1
    unique = sorted(counts)
    if not unique:
        return [float(CONNECTIVITY_FACTOR)]

    scoped: list[float] = []
    for i, a in enumerate(unique):
        for b in unique[i:]:
            if a == b and counts[a] < 2 and len(unique) > 1:
                continue
            pair_key = (a, b) if a <= b else (b, a)
            if pair_key in spec._pair_dict:
                scoped.append(float(spec._pair_dict[pair_key]))
            else:
                scoped.append(
                    float(spec._element_dict.get(a, float(CONNECTIVITY_FACTOR)))
                )
                if b != a:
                    scoped.append(
                        float(spec._element_dict.get(b, float(CONNECTIVITY_FACTOR)))
                    )
    return scoped or [float(CONNECTIVITY_FACTOR)]


def max_connectivity_scale(
    spec: NormalizedConnectivityFactor,
    symbols: Sequence[str] | None = None,
) -> float:
    """Largest multiplier in the spec (scoped to ``symbols`` when provided)."""
    return max(_scale_values(spec, symbols))


def min_connectivity_scale(
    spec: NormalizedConnectivityFactor,
    symbols: Sequence[str] | None = None,
) -> float:
    """Smallest multiplier in the spec (scoped to ``symbols`` when provided)."""
    return min(_scale_values(spec, symbols))


def max_pair_bond_threshold(
    syms_a: Sequence[str],
    syms_b: Sequence[str],
    spec: NormalizedConnectivityFactor,
) -> float:
    """Maximum ``pair_bond_threshold`` across all element pairs in ``syms_a x syms_b``."""
    uniq_a = set(syms_a)
    uniq_b = set(syms_b)
    if not uniq_a or not uniq_b:
        return 0.0
    radii = {s: get_covalent_radius(s) for s in (uniq_a | uniq_b)}
    return max(
        pair_bond_threshold(radii[sa], radii[sb], sa, sb, spec)
        for sa in uniq_a
        for sb in uniq_b
    )


def format_connectivity_factor(spec: NormalizedConnectivityFactor) -> str:
    """Human-readable form for logs and error messages."""
    if spec.is_global():
        return f"{spec.global_factor:.2f}"
    parts: list[str] = []
    for sym, val in spec.element_items:
        parts.append(f"{sym}:{val:.2f}")
    for (a, b), val in spec.pair_items:
        parts.append(f"{a}-{b}:{val:.2f}")
    return "{" + ", ".join(parts) + "}"


def connectivity_factor_cache_key(spec: NormalizedConnectivityFactor) -> tuple:
    """Hashable cache key for template / placement caches."""
    if spec.is_global():
        return ("global", _require_global_factor(spec))
    return ("dict", spec.element_items, spec.pair_items)
