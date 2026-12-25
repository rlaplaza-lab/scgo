"""System-type policies and derived defaults."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ase import Atoms

from scgo.constants import DEFAULT_ADSORBATE_MOVE_SCALE
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import atoms_has_periodic_cell
from scgo.utils.validation import validate_composition, validate_int_bounds

if TYPE_CHECKING:
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig

SystemType = Literal[
    "gas_cluster",
    "surface_cluster",
    "gas_cluster_adsorbate",
    "surface_cluster_adsorbate",
    "surface",
    "surface_adsorbate",
]


@dataclass(frozen=True)
class SystemPolicy:
    """Behavior flags for a concrete system type."""

    system_type: SystemType
    uses_surface: bool
    has_adsorbate: bool
    slab_is_search_target: bool
    requires_slab_prefix_validation: bool
    needs_supported_deposit_validation: bool

    @property
    def neb_force_mic(self) -> bool:
        return self.uses_surface

    @property
    def neb_surface_cell_remap(self) -> bool:
        return self.uses_surface

    @property
    def constrain_adsorbate_moves(self) -> bool:
        return self.has_adsorbate

    @property
    def adsorbate_move_scale(self) -> float:
        return DEFAULT_ADSORBATE_MOVE_SCALE if self.has_adsorbate else 1.0

    @property
    def allow_composition_permutations(self) -> bool:
        # Core / mobile-slab atoms are isolated on tag == 0 when adsorbates are
        # present, so alloy swaps remain safe across all system types (opt out
        # via freeze_core_geometry=True).
        return True


SYSTEM_TYPE_POLICIES: dict[SystemType, SystemPolicy] = {
    "gas_cluster": SystemPolicy(
        system_type="gas_cluster",
        uses_surface=False,
        has_adsorbate=False,
        slab_is_search_target=False,
        requires_slab_prefix_validation=False,
        needs_supported_deposit_validation=False,
    ),
    "surface_cluster": SystemPolicy(
        system_type="surface_cluster",
        uses_surface=True,
        has_adsorbate=False,
        slab_is_search_target=False,
        requires_slab_prefix_validation=True,
        needs_supported_deposit_validation=True,
    ),
    "gas_cluster_adsorbate": SystemPolicy(
        system_type="gas_cluster_adsorbate",
        uses_surface=False,
        has_adsorbate=True,
        slab_is_search_target=False,
        requires_slab_prefix_validation=False,
        needs_supported_deposit_validation=False,
    ),
    "surface_cluster_adsorbate": SystemPolicy(
        system_type="surface_cluster_adsorbate",
        uses_surface=True,
        has_adsorbate=True,
        slab_is_search_target=False,
        requires_slab_prefix_validation=True,
        needs_supported_deposit_validation=True,
    ),
    "surface": SystemPolicy(
        system_type="surface",
        uses_surface=True,
        has_adsorbate=False,
        slab_is_search_target=True,
        requires_slab_prefix_validation=True,
        needs_supported_deposit_validation=False,
    ),
    "surface_adsorbate": SystemPolicy(
        system_type="surface_adsorbate",
        uses_surface=True,
        has_adsorbate=True,
        slab_is_search_target=True,
        requires_slab_prefix_validation=True,
        needs_supported_deposit_validation=True,
    ),
}


def get_system_policy(system_type: SystemType) -> SystemPolicy:
    """Return centralized behavior policy for one explicit system type."""
    try:
        return SYSTEM_TYPE_POLICIES[system_type]
    except KeyError as e:
        raise SCGOValidationError(
            f"Unknown system_type: {system_type!r}. Expected one of "
            f"{sorted(SYSTEM_TYPE_POLICIES)!r}."
        ) from e
    except TypeError as e:  # unhashable inputs (e.g. dict/list)
        raise SCGOValidationError(
            f"Invalid system_type: {system_type!r}. Expected one of "
            f"{sorted(SYSTEM_TYPE_POLICIES)!r}."
        ) from e


def select_scgo_minima_algorithm(
    n_atoms: int, system_type: SystemType
) -> Literal["simple", "bh", "ga"]:
    """Select global optimizer for composition size and system type.

    Uses the mobile-atom count (core + adsorbate symbols for adsorbate modes).
    Plain ``gas_cluster`` alone may use ``simple`` for 1-2 atoms; adsorbate and
    surface modes never select ``simple``.

    Placed here (rather than in :mod:`scgo.runner_go`) so that
    :mod:`scgo.runner_params` can use it without importing :mod:`scgo.runner_go`,
    which avoids a circular import between those two modules.
    """
    try:
        n_atoms_int = validate_int_bounds("n_atoms", n_atoms, min_val=1)
    except SCGOValidationError as exc:
        raise SCGOValidationError(
            f"select_scgo_minima_algorithm requires n_atoms >= 1, got {n_atoms!r}."
        ) from exc
    policy = get_system_policy(system_type)
    simple_allowed = not policy.uses_surface and not policy.has_adsorbate
    if n_atoms_int <= 2 and simple_allowed:
        return "simple"
    if n_atoms_int == 3:
        if policy.has_adsorbate:
            return "ga"
        return "bh"
    return "ga"


def resolve_structure_mic(
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
) -> bool:
    """Resolve MIC for GO/GA/BH structure comparators and population dedupe.

    Gas types always return ``False``. Surface types require ``surface_config``
    and return ``surface_config.comparator_use_mic``.

    Physical clash, connectivity, and deposition validation use
    :func:`resolve_physical_mic` based on actual slab PBC; TS pre-pair minima
    dedupe and NEB MIC use :func:`resolve_neb_mic`.
    """
    if not get_system_policy(system_type).uses_surface:
        return False
    if surface_config is None:
        raise SCGOValidationError(
            f"system_type={system_type!r} requires surface_config to resolve "
            "structure MIC."
        )
    return bool(surface_config.comparator_use_mic)


def resolve_physical_mic(
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    *,
    atoms: Atoms | None = None,
) -> bool:
    """Resolve physical MIC for clash, connectivity, and deposition geometry checks.

    Gas types always return ``False``. Surface types follow the actual periodic
    boundary conditions of the slab (``any(slab.pbc)`` with a non-zero cell),
    independent of :attr:`~scgo.surface.config.SurfaceSystemConfig.comparator_use_mic`.
    """
    if not get_system_policy(system_type).uses_surface:
        return False
    ref = surface_config.slab if surface_config is not None else atoms
    if ref is None:
        return False
    return atoms_has_periodic_cell(ref)


def resolve_neb_mic(system_type: SystemType) -> bool:
    """Resolve MIC for NEB interpolation, pair scoring geometry, and TS dedupe."""
    return bool(get_system_policy(system_type).neb_force_mic)


def resolve_connectivity_factor(
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    *,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    surface_config: SurfaceSystemConfig | None = None,
) -> NormalizedConnectivityFactor:
    """Resolve structure connectivity factor from explicit value or configs.

    Precedence: explicit ``connectivity_factor`` →
    ``ClusterAdsorbateConfig.structure_connectivity_factor`` →
    ``SurfaceSystemConfig.structure_connectivity_factor`` → module default ``1.2``.

    Accepts a global float or a dict of per-element and/or per-pair multipliers
    (see :mod:`scgo.system_types.connectivity_factor`).
    """
    if connectivity_factor is not None:
        return normalize_connectivity_factor(connectivity_factor)
    if cluster_adsorbate_config is not None:
        return normalize_connectivity_factor(
            cluster_adsorbate_config.structure_connectivity_factor,
            name="structure_connectivity_factor",
        )
    if surface_config is not None:
        return normalize_connectivity_factor(
            surface_config.structure_connectivity_factor,
            name="structure_connectivity_factor",
        )
    return normalize_connectivity_factor(None)


def validate_system_type_settings(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
) -> None:
    """Validate system-type companion settings."""
    policy = get_system_policy(system_type)
    if policy.uses_surface and surface_config is None:
        raise SCGOValidationError(
            f"system_type={system_type!r} requires surface_config to be provided."
        )
    if not policy.uses_surface and surface_config is not None:
        raise SCGOValidationError(
            f"system_type={system_type!r} does not allow surface_config. "
            "Use a surface or surface_* system type."
        )
    if surface_config is not None and not isinstance(
        surface_config, SurfaceSystemConfig
    ):
        raise SCGOValidationError(
            "surface_config must be a SurfaceSystemConfig instance, "
            f"got {type(surface_config).__name__}."
        )
    if policy.slab_is_search_target and surface_config is not None:
        from scgo.surface.partition import validate_slab_search_config

        validate_slab_search_config(surface_config)


def resolve_and_validate_surface_config(
    system_type: SystemType,
    sources: Sequence[tuple[str, Any]],
    *,
    validate_settings: bool = True,
) -> SurfaceSystemConfig | None:
    """Resolve and validate ``surface_config`` across one or more labeled sources.

    Every non-``None`` source must be a
    :class:`~scgo.surface.config.SurfaceSystemConfig` and all non-``None``
    sources must agree. When ``validate_settings`` is True, also calls
    :func:`validate_system_type_settings`.
    """
    resolved: SurfaceSystemConfig | None = None
    resolved_label: str | None = None
    for label, candidate in sources:
        if candidate is None:
            continue
        if not isinstance(candidate, SurfaceSystemConfig):
            raise SCGOValidationError(
                f"{label} must be a SurfaceSystemConfig instance or None, "
                f"got {type(candidate).__name__}."
            )
        if resolved is None:
            resolved = candidate
            resolved_label = label
        elif candidate != resolved:
            raise SCGOValidationError(f"{resolved_label} and {label} disagree.")
    if validate_settings:
        validate_system_type_settings(
            system_type=system_type,
            surface_config=resolved,
        )
    return resolved


def validate_system_composition(
    composition: Sequence[str],
    policy: SystemPolicy,
) -> None:
    """Validate ``composition`` allowing empty lists on bare slab-as-search-target systems."""
    validate_composition(
        composition,
        allow_empty=policy.slab_is_search_target and not policy.has_adsorbate,
    )


def uses_surface(system_type: SystemType) -> bool:
    return get_system_policy(system_type).uses_surface


def slab_is_search_target(system_type: SystemType) -> bool:
    """Return True when GA/BH search top slab layers (not only deposited mobile)."""
    return get_system_policy(system_type).slab_is_search_target


ClusterAdsorbateTargetMode = Literal[
    "any",
    "adsorbate_repositioning",
    "nanoparticle_restructuring",
]

CLUSTER_ADSORBATE_SYSTEM_TYPES: frozenset[SystemType] = frozenset(
    {"gas_cluster_adsorbate", "surface_cluster_adsorbate"}
)

_VALID_TARGET_MODES: frozenset[str] = frozenset(
    {"any", "adsorbate_repositioning", "nanoparticle_restructuring"}
)


def normalize_cluster_adsorbate_target_mode(
    mode: str | None,
    *,
    param_name: str = "ts_target_mode",
) -> ClusterAdsorbateTargetMode:
    """Normalize an optional cluster+adsorbate target mode string."""
    if mode is None:
        return "any"
    if not isinstance(mode, str):
        raise SCGOValidationError(
            f"{param_name} must be a string or None, got {type(mode).__name__}."
        )
    key = mode.strip().lower()
    if key not in _VALID_TARGET_MODES:
        raise SCGOValidationError(
            f"Unsupported {param_name}={mode!r}. Expected one of "
            "['any', 'adsorbate_repositioning', 'nanoparticle_restructuring']."
        )
    return key  # type: ignore[return-value]


def effective_cluster_adsorbate_target_mode(
    mode: str | None,
    *,
    freeze_core_geometry: bool = False,
    param_name: str = "ts_target_mode",
) -> ClusterAdsorbateTargetMode:
    """Return normalized target mode, promoting ``'any'`` under ``freeze_core_geometry``."""
    eff = normalize_cluster_adsorbate_target_mode(mode, param_name=param_name)
    if freeze_core_geometry and eff == "any":
        return "adsorbate_repositioning"
    return eff


def validate_cluster_adsorbate_targeting(
    *,
    system_type: SystemType,
    target_mode: str | None = None,
    freeze_core_geometry: Any = False,
    reference_core: Any = None,
    param_prefix: str = "ts",
) -> ClusterAdsorbateTargetMode:
    """Validate cluster+adsorbate mechanism-targeting and rigid-core settings."""
    mode_param = f"{param_prefix}_target_mode"
    resolved_mode = normalize_cluster_adsorbate_target_mode(
        target_mode, param_name=mode_param
    )
    if not isinstance(freeze_core_geometry, bool):
        raise SCGOValidationError(
            f"freeze_core_geometry must be a bool, got {freeze_core_geometry!r}."
        )
    if reference_core is not None and not isinstance(reference_core, Atoms):
        raise SCGOValidationError(
            f"reference_core must be an ase.Atoms instance or None, "
            f"got {type(reference_core).__name__}."
        )
    if (
        resolved_mode != "any" or freeze_core_geometry or reference_core is not None
    ) and system_type not in CLUSTER_ADSORBATE_SYSTEM_TYPES:
        raise SCGOValidationError(
            f"{mode_param}={resolved_mode!r} / freeze_core_geometry={freeze_core_geometry} "
            f"is only supported for {sorted(CLUSTER_ADSORBATE_SYSTEM_TYPES)}, "
            f"got system_type={system_type!r}."
        )
    if reference_core is not None and not freeze_core_geometry:
        raise SCGOValidationError("reference_core requires freeze_core_geometry=True.")
    if freeze_core_geometry and resolved_mode == "nanoparticle_restructuring":
        raise SCGOValidationError(
            f"freeze_core_geometry=True cannot be combined with "
            f"{mode_param}='nanoparticle_restructuring'."
        )
    return resolved_mode
