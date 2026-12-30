"""Canonical system-type definitions and validation helpers."""

from __future__ import annotations

from scgo.system_types.composition import (
    AdsorbateDefinition,
    AdsorbatesInput,
    build_adsorbate_definition_from_inputs,
    extract_adsorbate_definition_from_params,
    flatten_adsorbate_symbols,
    normalize_adsorbates_input,
    resolve_adsorbate_fragments,
    resolve_adsorbate_run_composition,
    resolve_mobile_composition,
    resolve_search_mobile_composition,
    validate_adsorbate_definition,
    validate_composition_against_adsorbate,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.system_types.dedup_geometry import (
    ResolvedUniquenessGeometry,
    resolve_uniqueness_geometry,
)
from scgo.system_types.params import (
    CalculatorKwargs,
    GLOptimizerParams,
    OptimizerSlotParams,
)
from scgo.system_types.policy import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    SYSTEM_TYPE_POLICIES,
    ClusterAdsorbateTargetMode,
    SystemPolicy,
    SystemType,
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
    normalize_cluster_adsorbate_target_mode,
    resolve_and_validate_surface_config,
    resolve_connectivity_factor,
    resolve_physical_mic,
    resolve_structure_mic,
    select_scgo_minima_algorithm,
    slab_is_search_target,
    uses_surface,
    validate_cluster_adsorbate_targeting,
    validate_system_type_settings,
)
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.system_types.validation import (
    _validate_adsorbate_tag_partition,
    validate_minimum_structure,
    validate_mobile_symbols_match_adsorbate_definition,
    validate_structure_for_system_type,
)

__all__ = [
    "AdsorbateDefinition",
    "AdsorbatesInput",
    "CLUSTER_ADSORBATE_SYSTEM_TYPES",
    "CalculatorKwargs",
    "ClusterAdsorbateTargetMode",
    "ConnectivityFactorInput",
    "GLOptimizerParams",
    "NormalizedConnectivityFactor",
    "OptimizerSlotParams",
    "ResolvedUniquenessGeometry",
    "SYSTEM_TYPE_POLICIES",
    "SystemPolicy",
    "StructureValidationPolicy",
    "SystemType",
    "_validate_adsorbate_tag_partition",
    "build_adsorbate_definition_from_inputs",
    "effective_cluster_adsorbate_target_mode",
    "extract_adsorbate_definition_from_params",
    "flatten_adsorbate_symbols",
    "get_system_policy",
    "normalize_adsorbates_input",
    "normalize_cluster_adsorbate_target_mode",
    "normalize_connectivity_factor",
    "resolve_adsorbate_fragments",
    "resolve_adsorbate_run_composition",
    "resolve_and_validate_surface_config",
    "resolve_connectivity_factor",
    "resolve_mobile_composition",
    "resolve_physical_mic",
    "resolve_search_mobile_composition",
    "resolve_structure_mic",
    "resolve_uniqueness_geometry",
    "select_scgo_minima_algorithm",
    "slab_is_search_target",
    "uses_surface",
    "validate_adsorbate_definition",
    "validate_cluster_adsorbate_targeting",
    "validate_composition_against_adsorbate",
    "validate_minimum_structure",
    "validate_mobile_symbols_match_adsorbate_definition",
    "validate_structure_for_system_type",
    "validate_system_type_settings",
]
