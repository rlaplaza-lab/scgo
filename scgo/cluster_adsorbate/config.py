"""Configuration for placing adsorbates on gas-phase metal clusters."""

from __future__ import annotations

from dataclasses import dataclass

from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.utils.validation import validate_int_bounds, validate_positive


@dataclass(frozen=True)
class ClusterAdsorbateConfig:
    """Placement settings for a small adsorbate fragment.

    ``None`` heights derive the covalent window; explicit heights are
    intersected with it. Steric scales stay at or above ``BLMIN_RATIO_DEFAULT``.
    """

    height_min: float | None = None
    height_max: float | None = None
    max_placement_attempts: int = 80
    blmin_ratio: float = BLMIN_RATIO_DEFAULT
    cell_margin: float = 6.0
    random_spin_about_normal: bool = True
    validate_combined_structure: bool = True
    structure_min_distance_factor: float = BLMIN_RATIO_DEFAULT
    structure_connectivity_factor: (
        ConnectivityFactorInput | NormalizedConnectivityFactor
    ) = CONNECTIVITY_FACTOR
    structure_check_clashes: bool = True
    structure_check_connectivity: bool = True

    def __post_init__(self) -> None:
        if self.height_min is not None:
            validate_positive("height_min", self.height_min, strict=True)
        if self.height_max is not None:
            validate_positive("height_max", self.height_max, strict=True)
        if (
            self.height_min is not None
            and self.height_max is not None
            and self.height_max < self.height_min
        ):
            raise SCGOValidationError("height_max must be >= height_min")
        validate_int_bounds(
            "max_placement_attempts", self.max_placement_attempts, min_val=1
        )
        validate_positive("blmin_ratio", self.blmin_ratio, strict=True)
        validate_positive("cell_margin", self.cell_margin, strict=True)
        validate_positive(
            "structure_min_distance_factor",
            self.structure_min_distance_factor,
            strict=True,
        )
        object.__setattr__(
            self,
            "structure_connectivity_factor",
            normalize_connectivity_factor(
                self.structure_connectivity_factor,
                name="structure_connectivity_factor",
            ),
        )

    @property
    def effective_blmin_ratio(self) -> float:
        """Steric floor ratio clamped to at least ``BLMIN_RATIO_DEFAULT``."""
        return max(float(self.blmin_ratio), BLMIN_RATIO_DEFAULT)

    @property
    def effective_min_distance_factor(self) -> float:
        """Structure clash factor clamped to at least ``BLMIN_RATIO_DEFAULT``."""
        return max(float(self.structure_min_distance_factor), BLMIN_RATIO_DEFAULT)


_DEFAULT_CLUSTER_ADSORBATE_CONFIG = ClusterAdsorbateConfig()


def resolve_cluster_adsorbate_config(
    config: ClusterAdsorbateConfig | None,
) -> ClusterAdsorbateConfig:
    """Return *config* unchanged, or the shared default config when it is ``None``."""
    if config is None:
        return _DEFAULT_CLUSTER_ADSORBATE_CONFIG
    return config
