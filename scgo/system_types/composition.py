"""Adsorbate role partitions and mobile-composition reconciliation."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeAlias, TypeGuard

from ase import Atoms

from scgo.constants import get_composition_counts
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.system_types.policy import SystemType, get_system_policy
from scgo.utils.validation import validation_context_prefix

AdsorbatesInput: TypeAlias = Atoms | list[Atoms] | tuple[Atoms, ...]  # noqa: UP040
AdsorbateFragmentInput: TypeAlias = AdsorbatesInput  # noqa: UP040


def _is_int_not_bool(value: object) -> TypeGuard[numbers.Integral]:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_adsorbate_fields(
    *,
    core_symbols: Any = None,
    adsorbate_symbols: Any = None,
    adsorbate_fragment_lengths: Any = None,
    fragment_anchor_index: Any = None,
    fragment_bond_axis: Any = None,
    prefix: str = "",
    strict_types: bool = True,
    check_sum: bool = False,
    check_bounds: bool = False,
) -> list[int] | None:
    """Validate ``AdsorbateDefinition`` fields; return normalized ``fragment_bond_axis``."""
    if strict_types:
        if core_symbols is not None and not (
            isinstance(core_symbols, list)
            and all(_is_nonempty_str(s) for s in core_symbols)
        ):
            raise SCGOValidationError(
                f"{prefix}adsorbate_definition['core_symbols'] must be a list[str] of non-empty symbols."
            )
        if adsorbate_symbols is not None and not (
            isinstance(adsorbate_symbols, list)
            and all(_is_nonempty_str(s) for s in adsorbate_symbols)
        ):
            raise SCGOValidationError(
                f"{prefix}adsorbate_definition['adsorbate_symbols'] must be a list[str] of non-empty symbols."
            )

    ads_len = len(adsorbate_symbols or [])
    if adsorbate_fragment_lengths is not None:
        if strict_types and not (
            isinstance(adsorbate_fragment_lengths, list)
            and all(_is_int_not_bool(x) for x in adsorbate_fragment_lengths)
        ):
            raise SCGOValidationError(
                f"{prefix}adsorbate_definition['adsorbate_fragment_lengths'] must be a list[int]."
            )
        for item in adsorbate_fragment_lengths:
            if _is_int_not_bool(item) and int(item) <= 0:
                raise SCGOValidationError(
                    f"{prefix}adsorbate_definition['adsorbate_fragment_lengths'] values must be positive."
                )
        if (
            check_sum
            and adsorbate_fragment_lengths
            and sum(adsorbate_fragment_lengths) != ads_len
        ):
            raise SCGOValidationError(
                f"{prefix}adsorbate_definition['adsorbate_fragment_lengths'] must sum to the "
                f"adsorbate length ({ads_len}), got {sum(adsorbate_fragment_lengths)}."
            )

    eff_lengths = (
        list(adsorbate_fragment_lengths)
        if adsorbate_fragment_lengths
        else ([ads_len] if ads_len else [])
    )
    max_frag_len = max(eff_lengths) if eff_lengths else 0

    if fragment_anchor_index is not None:
        if strict_types and not _is_int_not_bool(fragment_anchor_index):
            raise SCGOValidationError(
                f"{prefix}adsorbate_definition['fragment_anchor_index'] must be int or omitted, "
                f"got {fragment_anchor_index!r}."
            )
        if _is_int_not_bool(fragment_anchor_index):
            anchor_int = int(fragment_anchor_index)
            if anchor_int < 0:
                raise SCGOValidationError(
                    f"{prefix}adsorbate_definition['fragment_anchor_index'] must be non-negative, "
                    f"got {fragment_anchor_index!r}."
                )
            if check_bounds and eff_lengths and anchor_int >= max_frag_len:
                raise SCGOValidationError(
                    f"{prefix}adsorbate_definition['fragment_anchor_index']={fragment_anchor_index} "
                    f"is out of range for fragment lengths {eff_lengths}."
                )

    if fragment_bond_axis is None:
        return None
    if (
        not isinstance(fragment_bond_axis, (list, tuple))
        or len(fragment_bond_axis) != 2
        or not all(_is_int_not_bool(x) for x in fragment_bond_axis)
    ):
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['fragment_bond_axis'] must be a list or tuple "
            f"of two int indices, got {fragment_bond_axis!r}."
        )
    ia, ja = int(fragment_bond_axis[0]), int(fragment_bond_axis[1])
    if ia < 0 or ja < 0:
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['fragment_bond_axis'] indices must be "
            f"non-negative, got {fragment_bond_axis!r}."
        )
    if ia == ja:
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['fragment_bond_axis'] must specify two "
            f"distinct indices, got {fragment_bond_axis!r}."
        )
    if check_bounds and eff_lengths and (ia >= max_frag_len or ja >= max_frag_len):
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['fragment_bond_axis']={[ia, ja]!r} is out of "
            f"range for fragment lengths {eff_lengths}."
        )
    return [ia, ja]


@dataclass(frozen=True)
class AdsorbateDefinition:
    """Role and layout for ``*_adsorbate`` system types (gas or surface mobile region).

    Both ``core_symbols`` and ``adsorbate_symbols`` must be set (use ``[]`` for
    the side that is empty). They must form an **ordered** partition of the run
    ``composition`` such that
    ``composition == core_symbols + adsorbate_symbols`` (list equality, same
    length and order for the mobile atoms). Element symbols may appear in both
    lists (e.g. oxide cores with O-containing adsorbates). The slab, if any, is *not* part of
    ``composition``.

    **Empty core** (``core_symbols=[]``): all mobile atoms are in
    ``adsorbate_symbols``.

    Build a core cluster, place rigid fragment(s) with
    :func:`~scgo.cluster_adsorbate.placement.place_fragment_on_cluster` (one site per fragment),
    then (for surface) deposit. Pass ``adsorbates`` as ``list[Atoms]`` with one
    entry per fragment at the runner API; ``adsorbate_fragment_lengths`` must match.
    When ``fragment_bond_axis`` is omitted, placement infers an axis if the
    anchor atom has exactly one bonded neighbor (OH, CO, the O-O bond of OOH).
    Anchors with several neighbors, such as water, keep a random orientation.
    """

    core_symbols: list[str] = field(default_factory=list)
    adsorbate_symbols: list[str] = field(default_factory=list)
    adsorbate_fragment_lengths: list[int] = field(default_factory=list)
    fragment_anchor_index: int | None = None
    fragment_bond_axis: list[int] | tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.core_symbols, (list, tuple)):
            object.__setattr__(self, "core_symbols", list(self.core_symbols))
        if isinstance(self.adsorbate_symbols, (list, tuple)):
            object.__setattr__(self, "adsorbate_symbols", list(self.adsorbate_symbols))
        if isinstance(self.adsorbate_fragment_lengths, (list, tuple)):
            lengths_copy = [
                int(x) if _is_int_not_bool(x) else x
                for x in self.adsorbate_fragment_lengths
            ]
            object.__setattr__(self, "adsorbate_fragment_lengths", lengths_copy)
        if _is_int_not_bool(self.fragment_anchor_index):
            object.__setattr__(
                self, "fragment_anchor_index", int(self.fragment_anchor_index)
            )
        norm_axis = _validate_adsorbate_fields(
            adsorbate_fragment_lengths=self.adsorbate_fragment_lengths,
            fragment_anchor_index=self.fragment_anchor_index,
            fragment_bond_axis=self.fragment_bond_axis,
            strict_types=False,
        )
        if norm_axis is not None:
            object.__setattr__(self, "fragment_bond_axis", norm_axis)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdsorbateDefinition:
        """Build a validated :class:`AdsorbateDefinition` from a plain mapping.

        Used at the runtime boundary where ``adsorbate_definition`` arrives as a
        user-supplied dict (e.g. inside ``params``). Missing keys default to an
        empty list / ``None`` so this mirrors the previous ``total=False``
        TypedDict semantics.
        """
        core = data.get("core_symbols")
        ads = data.get("adsorbate_symbols")
        lengths = data.get("adsorbate_fragment_lengths")
        anchor = data.get("fragment_anchor_index")
        bond_axis = data.get("fragment_bond_axis")
        norm_axis = _validate_adsorbate_fields(
            core_symbols=core,
            adsorbate_symbols=ads,
            adsorbate_fragment_lengths=lengths,
            fragment_anchor_index=anchor,
            fragment_bond_axis=bond_axis,
            strict_types=True,
            check_sum=True,
        )
        return cls(
            core_symbols=core or [],
            adsorbate_symbols=ads or [],
            adsorbate_fragment_lengths=lengths or [],
            fragment_anchor_index=anchor,
            fragment_bond_axis=norm_axis,
        )

    @property
    def n_core(self) -> int:
        return len(self.core_symbols)

    @property
    def n_adsorbate(self) -> int:
        return len(self.adsorbate_symbols)

    @property
    def effective_fragment_lengths(self) -> list[int]:
        """Fragment lengths, defaulting to one fragment spanning all adsorbate atoms."""
        lengths = list(self.adsorbate_fragment_lengths)
        if lengths:
            return lengths
        return [len(self.adsorbate_symbols)] if self.adsorbate_symbols else []


def as_adsorbate_definition(
    obj: Any,
) -> AdsorbateDefinition | None:
    """Coerce a boundary value into an :class:`AdsorbateDefinition` or ``None``.

    Accepts ``None``, a plain dict (via :meth:`AdsorbateDefinition.from_dict`), or
    an already-built :class:`AdsorbateDefinition`.
    """
    if obj is None:
        return None
    if isinstance(obj, AdsorbateDefinition):
        return obj
    if isinstance(obj, Mapping):
        return AdsorbateDefinition.from_dict(obj)
    raise SCGOValidationError(
        f"adsorbate_definition must be a mapping/dict or AdsorbateDefinition, got "
        f"{type(obj).__name__}."
    )


def _reject_adsorbate_inputs_for_non_adsorbate(
    *,
    system_type: SystemType,
    adsorbates: AdsorbatesInput | None,
    adsorbate_definition: AdsorbateDefinition | None,
    context: str,
) -> None:
    prefix = validation_context_prefix(context)
    if adsorbates is not None:
        raise SCGOValidationError(
            f"{prefix}does not accept adsorbates for system_type={system_type!r}."
        )
    if adsorbate_definition is not None:
        raise SCGOValidationError(
            f"{prefix}does not accept adsorbate_definition for "
            f"system_type={system_type!r}."
        )


def resolve_search_mobile_composition(
    *,
    system_type: SystemType,
    composition: list[str],
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> list[str]:
    """Return the GA/BH search-mobile symbol list for algorithm sizing and operators.

    For cluster modes this is ``composition`` (adsorbate-reconciled). For
    slab-as-target modes it is top-layer slab symbols plus any adsorbate symbols.
    """
    policy = get_system_policy(system_type)
    if not policy.slab_is_search_target:
        return list(composition)

    if surface_config is None:
        raise SCGOValidationError(
            f"system_type={system_type!r} requires surface_config to resolve "
            "search-mobile composition."
        )
    from scgo.surface.partition import resolve_slab_search_partition

    part = resolve_slab_search_partition(surface_config)
    mobile = list(part.mobile_slab_symbols)
    if policy.has_adsorbate:
        if adsorbate_definition is not None:
            mobile.extend(str(s) for s in adsorbate_definition.adsorbate_symbols)
        elif composition:
            # Adsorbate-only composition input (no core).
            mobile.extend(str(s) for s in composition)
    return mobile


def _strip_adsorbate_symbols(
    composition: list[str],
    adsorbate_symbols: list[str],
) -> list[str] | None:
    """Return ``composition`` minus one of each adsorbate symbol, or ``None``."""
    remaining = list(composition)
    for symbol in adsorbate_symbols:
        try:
            remaining.remove(symbol)
        except ValueError:
            return None
    return remaining


def resolve_mobile_composition(
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition,
    *,
    context: str = "",
) -> tuple[list[str], AdsorbateDefinition]:
    """Return ``(reconciled mobile composition, reconciled adsorbate definition)``.

    Does NOT mutate the input ``adsorbate_definition``. When a full mobile formula
    is reconciled by stripping known ``adsorbate_symbols``, a copy with the
    corrected ``core_symbols`` is returned as the second element; otherwise the
    original (unmodified) definition is returned. Callers must use the returned
    definition rather than relying on in-place mutation.
    """
    prefix = validation_context_prefix(context)
    core_list = list(adsorbate_definition.core_symbols)
    ads_list = list(adsorbate_definition.adsorbate_symbols)
    expected = core_list + ads_list
    comp = [str(s) for s in composition]

    if comp == expected:
        return expected, adsorbate_definition

    comp_counts = get_composition_counts(comp)
    exp_counts = get_composition_counts(expected)
    if comp_counts == exp_counts or (
        ads_list and comp_counts == get_composition_counts(core_list)
    ):
        return expected, adsorbate_definition

    if ads_list:
        derived_core = _strip_adsorbate_symbols(comp, ads_list)
        if derived_core is not None:
            reconciled = replace(adsorbate_definition, core_symbols=derived_core)
            return derived_core + ads_list, reconciled

    raise SCGOValidationError(
        f"{prefix}composition must match core_symbols + adsorbate_symbols: "
        f"got counts {dict(comp_counts)}, expected {dict(exp_counts)}."
    )


def extract_adsorbate_definition_from_params(
    params: Mapping[str, Any] | None,
) -> AdsorbateDefinition | None:
    if not params:
        return None
    return as_adsorbate_definition(params.get("adsorbate_definition"))


def resolve_adsorbate_run_composition(
    *,
    system_type: SystemType,
    composition: list[str],
    adsorbates: AdsorbatesInput | None,
    preset_adsorbate_definition: AdsorbateDefinition | None,
    context: str,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[AdsorbateDefinition | None, list[Atoms] | None, list[str]]:
    """Build or reconcile mobile composition for adsorbate runs (gas or surface).

    Uses explicit ``adsorbates`` when provided; otherwise reconciles ``composition``
    against a preset ``adsorbate_definition`` from params.
    """
    policy = get_system_policy(system_type)
    comp = [str(s) for s in composition]

    if not policy.has_adsorbate:
        _reject_adsorbate_inputs_for_non_adsorbate(
            system_type=system_type,
            adsorbates=adsorbates,
            adsorbate_definition=preset_adsorbate_definition,
            context=context,
        )
        return None, None, comp

    if adsorbates is not None:
        raw_axis = (
            preset_adsorbate_definition.fragment_bond_axis
            if preset_adsorbate_definition is not None
            else None
        )
        axis_copy = list(raw_axis) if isinstance(raw_axis, (list, tuple)) else raw_axis
        return build_adsorbate_definition_from_inputs(
            system_type=system_type,
            composition=comp,
            adsorbates=adsorbates,
            context=context,
            connectivity_factor=connectivity_factor,
            fragment_anchor_index=(
                preset_adsorbate_definition.fragment_anchor_index
                if preset_adsorbate_definition is not None
                else None
            ),
            fragment_bond_axis=axis_copy,
        )

    if preset_adsorbate_definition is not None:
        full_comp, ads_def = resolve_mobile_composition(
            comp, preset_adsorbate_definition, context=context
        )
        validate_adsorbate_definition(
            system_type=system_type,
            composition=full_comp,
            adsorbate_definition=ads_def,
            context=context,
        )
        return ads_def, None, full_comp

    return build_adsorbate_definition_from_inputs(
        system_type=system_type,
        composition=comp,
        adsorbates=None,
        context=context,
        connectivity_factor=connectivity_factor,
    )


def validate_composition_against_adsorbate(
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition,
    *,
    context: str = "",
) -> tuple[list[str], list[str]]:
    """Check composition against the core/adsorbate partition; return both lists.

    ``composition`` may match ``core_symbols + adsorbate_symbols`` exactly, share
    the same element counts in a different order, list only ``core_symbols``, or
    be a full mobile formula from which ``adsorbate_symbols`` are stripped.
    """
    prefix = validation_context_prefix(context)
    core_list = list(adsorbate_definition.core_symbols)
    ads_list = list(adsorbate_definition.adsorbate_symbols)

    if not composition and not core_list and not ads_list:
        return core_list, ads_list
    if len(core_list) == 0 and len(ads_list) == 0:
        raise SCGOValidationError(
            f"{prefix}core_symbols and adsorbate_symbols cannot both be empty unless composition is also empty."
        )

    _, adsorbate_definition = resolve_mobile_composition(
        list(composition), adsorbate_definition, context=context
    )
    return list(adsorbate_definition.core_symbols), list(
        adsorbate_definition.adsorbate_symbols
    )


def validate_adsorbate_definition(
    *,
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    context: str,
) -> None:
    """Validate explicit adsorbate role definition for high-level runners."""
    policy = get_system_policy(system_type)
    prefix = validation_context_prefix(context)
    if not policy.has_adsorbate:
        if adsorbate_definition is not None:
            raise SCGOValidationError(
                f"{prefix}received adsorbate_definition for non-adsorbate "
                f"system_type={system_type!r}."
            )
        return

    if adsorbate_definition is None:
        raise SCGOValidationError(
            f"{prefix}requires adsorbate_definition when system_type={system_type!r}."
        )

    if not all(_is_nonempty_str(s) for s in adsorbate_definition.core_symbols):
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['core_symbols'] must contain non-empty str symbols."
        )
    if not all(_is_nonempty_str(s) for s in adsorbate_definition.adsorbate_symbols):
        raise SCGOValidationError(
            f"{prefix}adsorbate_definition['adsorbate_symbols'] must contain non-empty str symbols."
        )

    core_list, ads_list = validate_composition_against_adsorbate(
        composition, adsorbate_definition, context=context
    )

    if policy.slab_is_search_target and core_list:
        raise SCGOValidationError(
            f"{prefix}system_type={system_type!r} does not support metal cores "
            "(slab top layers are the search core). Pass adsorbates only."
        )

    _validate_adsorbate_fields(
        adsorbate_symbols=ads_list,
        adsorbate_fragment_lengths=adsorbate_definition.adsorbate_fragment_lengths,
        fragment_anchor_index=adsorbate_definition.fragment_anchor_index,
        fragment_bond_axis=adsorbate_definition.fragment_bond_axis,
        prefix=prefix,
        strict_types=True,
        check_sum=True,
        check_bounds=True,
    )


def resolve_adsorbate_fragments(
    templates: AdsorbateFragmentInput | None,
    adsorbate_definition: AdsorbateDefinition,
    *,
    context: str = "",
) -> list[Atoms]:
    """Normalize fragment templates and validate them against the adsorbate definition."""
    from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths

    prefix = validation_context_prefix(context)
    if templates is None:
        raise SCGOValidationError(
            f"{prefix}adsorbate fragment template(s) are required."
        )
    if not isinstance(templates, (Atoms, list, tuple)):
        raise SCGOValidationError(
            f"{prefix}adsorbate fragment template(s) must be ase.Atoms or list[Atoms], "
            f"got {type(templates).__name__}."
        )
    fragments = normalize_adsorbates_input(templates, context=context)

    raw_lengths = adsorbate_definition.effective_fragment_lengths
    lengths = parse_positive_fragment_lengths(raw_lengths) if raw_lengths else []
    ads_symbols = list(adsorbate_definition.adsorbate_symbols)

    if len(fragments) != len(lengths):
        if (
            len(fragments) == 1
            and len(fragments[0]) == sum(lengths)
            and len(lengths) > 1
        ):
            raise SCGOValidationError(
                f"{prefix}found one combined adsorbate template for "
                f"{len(lengths)} fragments. Pass adsorbates as list[Atoms] "
                "with one entry per fragment."
            )
        raise SCGOValidationError(
            f"{prefix}fragment template count ({len(fragments)}) must match "
            f"adsorbate_fragment_lengths ({len(lengths)})."
        )

    offset = 0
    for idx, (frag, frag_len) in enumerate(zip(fragments, lengths, strict=True)):
        if len(frag) != frag_len:
            raise SCGOValidationError(
                f"{prefix}adsorbate fragment {idx} has len={len(frag)}, "
                f"expected {frag_len}."
            )
        expected_symbols = ads_symbols[offset : offset + frag_len]
        if expected_symbols and list(frag.get_chemical_symbols()) != expected_symbols:
            raise SCGOValidationError(
                f"{prefix}adsorbate fragment {idx} symbols "
                f"{frag.get_chemical_symbols()!r} do not match expected "
                f"{expected_symbols!r}."
            )
        offset += frag_len
    return fragments


def normalize_adsorbates_input(
    adsorbates: AdsorbatesInput | None, *, context: str
) -> list[Atoms]:
    prefix = validation_context_prefix(context)
    if adsorbates is None:
        raise SCGOValidationError(
            f"{prefix}adsorbates is required for adsorbate system types."
        )

    items = list(adsorbates) if isinstance(adsorbates, (list, tuple)) else [adsorbates]
    out: list[Atoms] = []

    for idx, item in enumerate(items):
        if not isinstance(item, Atoms):
            raise SCGOValidationError(
                f"{prefix}adsorbates[{idx}] must be ase.Atoms, got {type(item).__name__}."
            )
        if len(item) == 0:
            raise SCGOValidationError(f"{prefix}adsorbates[{idx}] must not be empty.")
        out.append(item.copy())

    if not out:
        raise SCGOValidationError(
            f"{prefix}adsorbates must contain at least one fragment."
        )
    return out


def flatten_adsorbate_symbols(adsorbates: list[Atoms]) -> list[str]:
    symbols: list[str] = []
    for frag in adsorbates:
        symbols.extend([str(s) for s in frag.get_chemical_symbols()])
    return symbols


def build_adsorbate_definition_from_inputs(
    *,
    system_type: SystemType,
    composition: list[str],
    adsorbates: AdsorbatesInput | None,
    context: str,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    fragment_anchor_index: int | None = None,
    fragment_bond_axis: list[int] | tuple[int, int] | None = None,
) -> tuple[AdsorbateDefinition | None, list[Atoms] | None, list[str]]:
    from scgo.cluster_adsorbate.feasibility import (
        validate_adsorbate_placement_feasibility,
    )
    from scgo.system_types.validation import (
        _validate_input_adsorbate_fragments_connected,
    )

    policy = get_system_policy(system_type)
    if not policy.has_adsorbate:
        _reject_adsorbate_inputs_for_non_adsorbate(
            system_type=system_type,
            adsorbates=adsorbates,
            adsorbate_definition=None,
            context=context,
        )
        return None, None, list(composition)
    core_list = [str(s) for s in composition]
    fragments = normalize_adsorbates_input(adsorbates, context=context)
    _validate_input_adsorbate_fragments_connected(
        fragments,
        context=context,
        connectivity_factor=connectivity_factor,
    )
    ads_list = flatten_adsorbate_symbols(fragments)
    full_mobile_composition = list(core_list) + list(ads_list)
    ads_def = AdsorbateDefinition(
        core_symbols=core_list,
        adsorbate_symbols=ads_list,
        adsorbate_fragment_lengths=[len(frag) for frag in fragments],
        fragment_anchor_index=fragment_anchor_index,
        fragment_bond_axis=fragment_bond_axis,
    )
    validate_adsorbate_definition(
        system_type=system_type,
        composition=full_mobile_composition,
        adsorbate_definition=ads_def,
        context=context,
    )
    validate_adsorbate_placement_feasibility(
        core_list,
        ads_def.adsorbate_fragment_lengths,
        fragments,
        anchor_index=fragment_anchor_index,
        context=context,
    )
    return ads_def, fragments, full_mobile_composition
