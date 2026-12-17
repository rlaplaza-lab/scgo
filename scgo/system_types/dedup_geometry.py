"""Type-aware uniqueness geometry for structure de-duplication.

Resolves *what* to compare (role blocks) and *how strongly* each part counts
(weights, tolerances) for a given system type:

- ``surface`` / ``surface_adsorbate`` (slab-as-target): the mobile top layers
  are the region of interest and keep full weight.
- ``surface_cluster*`` (supported deposits): the support is included at a
  reduced default weight (:data:`scgo.constants.DEFAULT_SUPPORTED_SLAB_WEIGHT`).
  Relaxed runs use the mobile layers. On a frozen slab, the top two
  crystallographic layers are included so slab–deposit distances carry the
  adsorption registry without padding deep frozen bulk layers. Identical
  intra-slab pairs add nothing, and a lattice translation still matches under
  MIC. A different site does not. Sorted distances can still match a pure
  rotation of a homonuclear adsorbate on a symmetric slab. When
  ``comparator_pair_cor_max`` is ``"auto"``, the max single-distance gate
  resolves via :data:`SUPPORTED_CLUSTER_PAIR_COR_BOND_FRACTION` scaled by the
  active block's mean covalent bond length. Cumulative tolerance follows the
  shared :data:`DEFAULT_COMPARATOR_TOL`.
- Gas-phase clusters compare their deposit/adsorbate blocks directly.

Explicit user knobs always win: ``comparator_component_weights`` /
``comparator_cross_weight`` merge over the defaults, and explicit numeric
``comparator_pair_cor_max`` overrides bypass ``"auto"`` bond-fraction scaling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from scgo.constants import (
    DEFAULT_SUPPORTED_SLAB_WEIGHT,
    is_auto_sentinel,
)
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import resolve_slab_mobile_or_fixed_indices
from scgo.surface.partition import resolve_slab_search_partition
from scgo.system_types.composition import as_adsorbate_definition
from scgo.system_types.policy import SystemType, get_system_policy
from scgo.utils.comparators import (
    ComparatorBlock,
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    UniquenessSettings,
    _validate_block_role,
    resolve_pair_cor_max,
)
from scgo.utils.logging import get_logger

__all__ = [
    "ResolvedUniquenessGeometry",
    "resolve_uniqueness_geometry",
]

logger = get_logger(__name__)

_SUPPORTED_CLUSTER_TYPES = frozenset({"surface_cluster", "surface_cluster_adsorbate"})


@dataclass(frozen=True)
class ResolvedUniquenessGeometry:
    """Everything a uniqueness comparator needs, resolved for one system type."""

    settings: UniquenessSettings
    blocks: ComparatorBlocks | None
    component_weights: dict[str, float]
    cross_weight: float

    def build_comparator(
        self,
        *,
        n_top: int,
        mic: bool = False,
    ) -> PureInteratomicDistanceComparator:
        """Construct a comparator with this geometry's blocks and merged weights."""
        return PureInteratomicDistanceComparator(
            n_top=n_top,
            tol=self.settings.comparator_tol,
            pair_cor_max=float(self.settings.comparator_pair_cor_max),  # type: ignore[arg-type]
            mic=mic,
            blocks=self.blocks,
            component_weights=self.component_weights if self.blocks else None,
            cross_weight=self.cross_weight,
        )


def _mobile_support_indices(config: SurfaceSystemConfig) -> tuple[int, ...]:
    """Indices of relaxable support atoms, mirroring ``attach_slab_constraints``."""
    slab = config.slab
    n_slab = len(slab)
    positions = np.asarray(slab.get_positions())
    axis = int(config.surface_normal_axis)

    if (
        config.n_relax_top_slab_layers is None
        and config.n_fix_bottom_slab_layers is None
    ):
        # fix_all_slab_atoms=False without a layer policy freezes nothing.
        mobile = set(range(n_slab))
    else:
        _fixed, mobile = resolve_slab_mobile_or_fixed_indices(
            positions,
            axis,
            n_relax_top_slab_layers=config.n_relax_top_slab_layers,
            n_fix_bottom_slab_layers=config.n_fix_bottom_slab_layers,
        )

    return tuple(sorted(int(i) for i in mobile))


def _merge_component_weights(
    defaults: dict[str, float],
    overrides: Mapping[str, float] | None,
    present_roles: set[str],
) -> dict[str, float]:
    merged = {role: w for role, w in defaults.items() if role in present_roles}
    for role, weight in (overrides or {}).items():
        _validate_block_role(role)
        if isinstance(weight, bool):
            raise SCGOValidationError(
                f"comparator_component_weights[{role!r}] must be a non-negative "
                f"finite float, got {weight!r}."
            )
        weight_f = float(weight)
        if not np.isfinite(weight_f) or weight_f < 0.0:
            raise SCGOValidationError(
                f"comparator_component_weights[{role!r}] must be a non-negative "
                f"finite float, got {weight!r}."
            )
        if role not in present_roles:
            raise SCGOValidationError(
                f"comparator_component_weights[{role!r}] given but this system "
                f"has no {role!r} block (present: {sorted(present_roles)})."
            )
        merged[role] = weight_f
    return merged


def _validate_counts(
    system_type: SystemType,
    counts: tuple[int, int],
) -> tuple[int, int]:
    if len(counts) != 2:
        raise SCGOValidationError(
            f"counts must be a 2-tuple (n_deposit, n_adsorbate), got {counts!r}."
        )
    raw_dep, raw_ads = counts
    if (
        isinstance(raw_dep, bool)
        or isinstance(raw_ads, bool)
        or not isinstance(raw_dep, int)
        or not isinstance(raw_ads, int)
    ):
        raise SCGOValidationError(
            f"counts must contain non-negative ints, got {counts!r}."
        )
    if raw_dep < 0 or raw_ads < 0:
        raise SCGOValidationError(
            f"counts entries must be non-negative, got {counts!r}."
        )
    if not get_system_policy(system_type).has_adsorbate and raw_ads != 0:
        raise SCGOValidationError(
            f"system_type={system_type!r} does not have adsorbates; "
            f"expected counts[1] == 0, got {counts!r}."
        )
    return raw_dep, raw_ads


def _frozen_registry_support_indices(config: SurfaceSystemConfig) -> tuple[int, ...]:
    """Top 2 crystallographic slab layers sufficient to distinguish adsorption registry."""
    slab = config.slab
    n_slab = len(slab)
    if n_slab == 0:
        return ()
    positions = np.asarray(slab.get_positions(), dtype=float)
    axis = int(config.surface_normal_axis)
    _fixed, top_two = resolve_slab_mobile_or_fixed_indices(
        positions,
        axis,
        n_relax_top_slab_layers=2,
    )
    if not top_two:
        return tuple(range(n_slab))
    return tuple(sorted(int(i) for i in top_two))


def _infer_active_symbols(
    *,
    system_type: SystemType,
    n_atoms: int,
    symbols: Sequence[str] | None,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: Any,
    ranges: list[tuple[str, tuple[int, ...]]],
) -> list[str] | None:
    """Resolve element symbols of the actively compared mobile/deposit/adsorbate blocks."""
    if symbols is not None:
        sym_list = [str(s) for s in symbols]
        if len(sym_list) == n_atoms:
            picked: list[str] = []
            for role, idx in ranges:
                if (
                    role != "mobile_slab"
                    or get_system_policy(system_type).slab_is_search_target
                ):
                    picked.extend(sym_list[i] for i in idx)
            return picked or sym_list
        if sym_list:
            return sym_list

    ads_def = as_adsorbate_definition(adsorbate_definition)
    policy = get_system_policy(system_type)
    if policy.slab_is_search_target and surface_config is not None:
        part = resolve_slab_search_partition(surface_config)
        out = [str(s) for s in part.mobile_slab_symbols]
        if ads_def is not None:
            out.extend(str(s) for s in ads_def.adsorbate_symbols)
        return out or None
    if ads_def is not None:
        n_deposit = sum(len(idx) for role, idx in ranges if role == "deposit")
        core_syms = [str(s) for s in ads_def.core_symbols]
        if n_deposit > 0 and not core_syms:
            return None
        out = core_syms + [str(s) for s in ads_def.adsorbate_symbols]
        if out:
            return out
    return None


def resolve_uniqueness_geometry(
    *,
    system_type: SystemType,
    n_atoms: int,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: Any = None,
    counts: tuple[int, int] | None = None,
    settings: UniquenessSettings | None = None,
    symbols: Sequence[str] | None = None,
) -> ResolvedUniquenessGeometry:
    """Resolve role blocks, weights, and tolerances for one system type.

    Args:
        system_type: Resolved system type.
        n_atoms: Total atom count of the structures being compared. Must match
            the stored layout: ``[slab][deposit][adsorbates]``, or
            ``[fixed bottom][mobile top layers][adsorbates]`` for slab-as-target
            types.
        surface_config: Required for every surface system type.
        adsorbate_definition: Adsorbate definition used to split the
            deposit/adsorbate suffixes (may be ``None`` when ``counts`` given).
        counts: Optional ``(n_deposit, n_adsorbate)`` override for callers that
            already know the split (e.g. TS mobile dims).
        settings: User geometry settings; ``component_weights`` /
            ``cross_weight`` override the type-aware defaults, and ``"auto"``
            ``comparator_pair_cor_max`` resolves via covalent bond-fraction
            gates (tighter for ``surface_cluster*`` supported deposits).

    Returns:
        :class:`ResolvedUniquenessGeometry`. Its ``blocks`` is ``None`` when
        fewer than two roles exist (the legacy trailing window is exactly right).
    """
    policy = get_system_policy(system_type)
    user_settings = settings or UniquenessSettings()
    validated_counts = (
        _validate_counts(system_type, counts) if counts is not None else None
    )

    if policy.slab_is_search_target:
        ranges = _slab_target_ranges(
            system_type=system_type,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            counts=validated_counts,
            n_atoms=n_atoms,
        )
        defaults: dict[str, float] = {"mobile_slab": 1.0, "adsorbate": 1.0}
        tighten = False
    elif policy.uses_surface:
        ranges, defaults = _supported_ranges(
            system_type=system_type,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            counts=validated_counts,
            n_atoms=n_atoms,
        )
        tighten = system_type in _SUPPORTED_CLUSTER_TYPES
    else:
        ranges = _gas_ranges(
            system_type=system_type,
            adsorbate_definition=adsorbate_definition,
            counts=validated_counts,
            n_atoms=n_atoms,
        )
        defaults = {"deposit": 1.0, "adsorbate": 1.0}
        tighten = False

    present_roles = {role for role, _idx in ranges}
    blocks: ComparatorBlocks | None = None
    if len(present_roles) >= 2:
        blocks = ComparatorBlocks(
            blocks=tuple(
                ComparatorBlock(role=role, indices=idx) for role, idx in ranges
            )
        )

    resolved_tol = float(user_settings.comparator_tol)
    raw_pair_cor = user_settings.comparator_pair_cor_max
    is_auto_pair_cor = is_auto_sentinel(raw_pair_cor, include_none=True)
    active_symbols = (
        _infer_active_symbols(
            system_type=system_type,
            n_atoms=n_atoms,
            symbols=symbols,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            ranges=ranges,
        )
        if is_auto_pair_cor
        else None
    )
    use_supported_tight = bool(tighten and blocks is not None)
    resolved_pair_cor = resolve_pair_cor_max(
        raw_pair_cor,
        symbols=active_symbols,
        supported_deposit=use_supported_tight,
    )
    if is_auto_pair_cor and use_supported_tight:
        logger.info(
            "Tighter %s uniqueness max-distance gate applied: "
            "pair_cor_max=%.3g (block-aware fingerprints)",
            system_type,
            resolved_pair_cor,
        )

    weights = _merge_component_weights(
        defaults, user_settings.component_weights, present_roles
    )
    if isinstance(user_settings.cross_weight, bool):
        raise SCGOValidationError(
            "comparator_cross_weight must be a non-negative finite float, "
            f"got {user_settings.cross_weight!r}."
        )
    cross_weight = float(user_settings.cross_weight)
    if not np.isfinite(cross_weight) or cross_weight < 0.0:
        raise SCGOValidationError(
            "comparator_cross_weight must be a non-negative finite float, "
            f"got {user_settings.cross_weight!r}."
        )

    return ResolvedUniquenessGeometry(
        settings=UniquenessSettings(
            comparator_tol=resolved_tol,
            comparator_pair_cor_max=resolved_pair_cor,
            component_weights=weights if blocks is not None else None,
            cross_weight=cross_weight,
        ),
        blocks=blocks,
        component_weights=weights,
        cross_weight=cross_weight,
    )


def _slab_target_ranges(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: Any,
    counts: tuple[int, int] | None,
    n_atoms: int,
) -> list[tuple[str, tuple[int, ...]]]:
    if surface_config is None:
        raise SCGOValidationError(
            f"system_type={system_type!r} requires surface_config."
        )
    partition = resolve_slab_search_partition(surface_config)
    n_slab = len(surface_config.slab)
    n_ads = _adsorbate_count(system_type, adsorbate_definition, counts)
    if counts is not None and counts[0] != 0:
        raise SCGOValidationError(
            f"system_type={system_type!r} has no separate deposit block; "
            f"expected counts[0] == 0, got {counts!r}."
        )
    if n_slab + n_ads != n_atoms:
        raise SCGOValidationError(
            f"system_type={system_type!r}: expected [slab][adsorbates] "
            f"layout (n_slab={n_slab}, n_ads={n_ads}, n_atoms={n_atoms})."
        )

    ranges: list[tuple[str, tuple[int, ...]]] = []
    if partition.n_fixed < n_slab:
        ranges.append(("mobile_slab", tuple(range(partition.n_fixed, n_slab))))
    if n_ads > 0:
        ranges.append(("adsorbate", tuple(range(n_slab, n_atoms))))
    if not ranges:
        raise SCGOValidationError(
            f"system_type={system_type!r} resolved an empty uniqueness partition."
        )
    return ranges


def _supported_ranges(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: Any,
    counts: tuple[int, int] | None,
    n_atoms: int,
) -> tuple[list[tuple[str, tuple[int, ...]]], dict[str, float]]:
    if surface_config is None:
        raise SCGOValidationError(
            f"system_type={system_type!r} requires surface_config."
        )
    n_slab = len(surface_config.slab)
    n_ads = _adsorbate_count(system_type, adsorbate_definition, counts)
    n_deposit = n_atoms - n_slab - n_ads
    if counts is not None and counts[0] != n_deposit:
        raise SCGOValidationError(
            f"system_type={system_type!r}: counts={counts!r} is inconsistent with "
            f"n_atoms={n_atoms} and n_slab={n_slab} (expected n_deposit={n_deposit})."
        )
    if n_deposit < 0 or (n_deposit == 0 and n_ads == 0):
        raise SCGOValidationError(
            f"system_type={system_type!r}: no mobile atoms after the slab "
            f"(n_atoms={n_atoms}, n_slab={n_slab}, n_ads={n_ads})."
        )

    defaults: dict[str, float] = {"deposit": 1.0, "adsorbate": 1.0}
    ranges: list[tuple[str, tuple[int, ...]]] = []
    if n_deposit > 0:
        ranges.append(("deposit", tuple(range(n_slab, n_slab + n_deposit))))
    if n_ads > 0:
        first_ads = n_slab + n_deposit
        ranges.append(("adsorbate", tuple(range(first_ads, n_atoms))))

    if not bool(surface_config.fix_all_slab_atoms):
        support = _mobile_support_indices(surface_config)
        if not support and n_slab > 0:
            support = _frozen_registry_support_indices(surface_config)
    else:
        # Top 2 slab layers capture fcc/hcp and Bernal α/β adsorption registry
        # without O(N_bulk * N_deposit) deep-slab distance dilution.
        support = _frozen_registry_support_indices(surface_config)
    if support:
        ranges.insert(0, ("mobile_slab", support))
        defaults["mobile_slab"] = DEFAULT_SUPPORTED_SLAB_WEIGHT
    return ranges, defaults


def _gas_ranges(
    *,
    system_type: SystemType,
    adsorbate_definition: Any,
    counts: tuple[int, int] | None,
    n_atoms: int,
) -> list[tuple[str, tuple[int, ...]]]:
    n_ads = _adsorbate_count(system_type, adsorbate_definition, counts)
    n_deposit = n_atoms - n_ads
    if counts is not None and counts[0] != n_deposit:
        raise SCGOValidationError(
            f"system_type={system_type!r}: counts={counts!r} is inconsistent with "
            f"n_atoms={n_atoms} (expected n_deposit={n_deposit})."
        )
    if n_deposit < 0 or (n_deposit == 0 and n_ads == 0):
        raise SCGOValidationError(
            f"No mobile atoms in gas-phase structure (n_atoms={n_atoms}, "
            f"n_ads={n_ads})."
        )
    ranges = []
    if n_deposit > 0:
        ranges.append(("deposit", tuple(range(n_deposit))))
    if n_ads > 0:
        ranges.append(("adsorbate", tuple(range(n_deposit, n_atoms))))
    return ranges


def _adsorbate_count(
    system_type: SystemType,
    adsorbate_definition: Any,
    counts: tuple[int, int] | None,
) -> int:
    if counts is not None:
        return int(counts[1])
    if not get_system_policy(system_type).has_adsorbate:
        return 0
    ads_def = as_adsorbate_definition(adsorbate_definition)
    if ads_def is None:
        raise SCGOValidationError(
            "Adsorbate system types require adsorbate_definition (or explicit "
            "counts) to resolve the uniqueness geometry."
        )
    return len(list(ads_def.adsorbate_symbols))
