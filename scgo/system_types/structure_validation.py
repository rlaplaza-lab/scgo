"""Frozen structural-validation flags shared by GO and TS gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from scgo.constants import (
    DEFAULT_BINDING_PENETRATION_TOLERANCE_A,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)

if TYPE_CHECKING:
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig


@dataclass(frozen=True)
class StructureValidationPolicy:
    """Flags for system-type structural validation.

    Public runners still take these as keywords and build one policy.
    Internal gates take the policy so a new flag is added here once.
    """

    connectivity_factor: (
        ConnectivityFactorInput | NormalizedConnectivityFactor | None
    ) = None
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None
    allow_cluster_fragmentation: bool = False
    allow_adsorbate_surface_detachment: bool = False
    enforce_adsorbate_subgraph_integrity: bool = True
    binding_penetration_tolerance_a: float = DEFAULT_BINDING_PENETRATION_TOLERANCE_A
    n_slab_deposit: int | None = None
    target_point_group: str | None = None
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX

    def __post_init__(self) -> None:
        object.__setattr__(self, "symmetry_tol", float(self.symmetry_tol))
        object.__setattr__(self, "symmetry_rmsd_max", float(self.symmetry_rmsd_max))
