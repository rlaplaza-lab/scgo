"""Configuration for cluster-on-surface (adsorbate + slab) workflows."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from scgo.constants import (
    DEFAULT_CLUSTER_INIT_VACUUM_A,
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
)
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.surface.layers import (
    detect_slab_layer_count,
    resolve_layer_cluster_threshold,
    validate_slab_layer_count_bounds,
    validate_slab_layer_policy,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import in_plane_pbc_mask
from scgo.utils.logging import get_logger
from scgo.utils.validation import (
    validate_in_range,
    validate_int_bounds,
    validate_positive,
    validate_surface_normal_axis,
)

logger = get_logger(__name__)


def normalize_slab_pbc(
    slab: Atoms,
    *,
    surface_normal_axis: int = 2,
) -> Atoms:
    """Ensure ``slab`` uses slab-like PBC: periodic in-plane, open along the vacuum axis.

    Mutates ``slab`` in place. Preserves explicit non-periodic in-plane axes
    (e.g. 1D nanoribbons) and clears periodicity on degenerate cell vectors.
    """
    validate_surface_normal_axis(surface_normal_axis)
    old = tuple(bool(x) for x in slab.pbc)
    slab.pbc = in_plane_pbc_mask(slab.cell, slab.pbc, surface_normal_axis)
    if old != tuple(bool(x) for x in slab.pbc):
        logger.debug(
            "Normalized slab PBC from %s to %s (vacuum axis %d)",
            old,
            tuple(bool(x) for x in slab.pbc),
            surface_normal_axis,
        )
    return slab


_SURFACE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
DEFAULT_SURFACE_NAME = "slab"
_MIN_RECOMMENDED_VACUUM_GAP_A = 6.0
_VALID_INIT_MODES: frozenset[str] = frozenset(
    {"smart", "template", "seed+growth", "random_spherical"}
)


def _validate_surface_name(name: str) -> str:
    """Return a filesystem-safe surface path-key segment."""
    cleaned = str(name).strip()
    if not cleaned:
        raise SCGOValidationError("surface name must be a non-empty string")
    if not _SURFACE_NAME_RE.fullmatch(cleaned):
        raise SCGOValidationError(
            f"surface name must be alphanumeric with optional '_' / '-' (got {name!r})"
        )
    return cleaned


@dataclass(frozen=True)
class SurfaceSystemConfig:
    """Describe a slab plus a movable adsorbate cluster for global optimization.

    Atom ordering in combined systems must be ``slab`` atoms first, then the
    ``len(composition)`` adsorbate atoms (matching ASE GA patches: ``n_top``
    trailing atoms are optimized). Pass the same instance to TS search
    (``get_ts_search_params(..., surface_config=...)`` or
    ``run_ts_search(..., ts_params=..., system_type=..., surface_config=...)``) so NEB uses the
    identical slab ``FixAtoms`` policy as local relaxation.
    At runtime, :func:`scgo.surface.validation.validate_surface_config_slab_prefix`
    checks that combined systems still begin with ``slab``'s symbols in order.

    **Slab motion during local relaxation** (three common modes; ``L`` is the
    number of distinct slab coordinate layers along ``surface_normal_axis``):

    ================================  ============================================
    Intent                            Settings
    ================================  ============================================
    Full slab frozen                  ``fix_all_slab_atoms=True`` (default)
    Frozen except top N slab layers   ``fix_all_slab_atoms=False`` and either
                                      ``n_relax_top_slab_layers=N``, or
                                      ``n_fix_bottom_slab_layers=L - N``
    Nothing on the slab frozen        ``fix_all_slab_atoms=False``,
                                      ``n_fix_bottom_slab_layers=None``,
                                      ``n_relax_top_slab_layers=None``
    ================================  ============================================

    For a typical slab with vacuum along ``z``, the adsorbate sits on the
    high-``z`` side; fixing the bottom ``L - N`` distinct layers is the
    same as leaving only the top ``N`` layers free to relax.

    Do not set ``n_relax_top_slab_layers`` or ``n_fix_bottom_slab_layers``
    together, or together with ``fix_all_slab_atoms=True``.

    ``None`` adsorption heights derive the covalent window of the lowest
    cluster atom. Explicit heights are intersected with that window.
    """

    slab: Atoms
    name: str = DEFAULT_SURFACE_NAME
    adsorption_height_min: float | None = None
    adsorption_height_max: float | None = None
    surface_normal_axis: int = 2
    fix_all_slab_atoms: bool = True
    n_fix_bottom_slab_layers: int | None = None
    n_relax_top_slab_layers: int | None = None
    comparator_use_mic: bool = True
    cluster_init_vacuum: float = DEFAULT_CLUSTER_INIT_VACUUM_A
    init_mode: str = "smart"
    max_placement_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS
    structure_connectivity_factor: (
        ConnectivityFactorInput | NormalizedConnectivityFactor
    ) = CONNECTIVITY_FACTOR
    defect_bias_probability: float = 0.0
    layer_cluster_threshold_ang: float | str | None = "auto"

    def __post_init__(self) -> None:
        # Copy slab so post-init pbc adjustments do not mutate a shared Atoms.
        object.__setattr__(self, "slab", copy_atoms(self.slab))
        object.__setattr__(self, "name", _validate_surface_name(self.name))
        slab = self.slab
        validate_surface_normal_axis(self.surface_normal_axis)
        resolve_layer_cluster_threshold(self.layer_cluster_threshold_ang)
        if self.adsorption_height_min is not None:
            validate_positive(
                "adsorption_height_min", self.adsorption_height_min, strict=True
            )
        if self.adsorption_height_max is not None:
            validate_positive(
                "adsorption_height_max", self.adsorption_height_max, strict=True
            )
        object.__setattr__(
            self,
            "structure_connectivity_factor",
            normalize_connectivity_factor(
                self.structure_connectivity_factor,
                name="structure_connectivity_factor",
            ),
        )
        if (
            self.adsorption_height_min is not None
            and self.adsorption_height_max is not None
            and self.adsorption_height_min > self.adsorption_height_max
        ):
            raise SCGOValidationError(
                "adsorption_height_min must be <= adsorption_height_max, "
                f"got {self.adsorption_height_min} and {self.adsorption_height_max}"
            )
        if len(slab) == 0:
            raise SCGOValidationError("slab must contain at least one atom")

        validate_in_range(
            "defect_bias_probability", self.defect_bias_probability, 0.0, 1.0
        )

        normalize_slab_pbc(slab, surface_normal_axis=self.surface_normal_axis)

        if not any(slab.pbc):
            raise SCGOValidationError(
                "Slab must have at least one periodic in-plane dimension with a "
                "non-zero cell vector."
            )

        validate_positive("cluster_init_vacuum", self.cluster_init_vacuum, strict=True)
        if self.init_mode not in _VALID_INIT_MODES:
            raise SCGOValidationError(
                f"init_mode must be one of {sorted(_VALID_INIT_MODES)}, "
                f"got {self.init_mode!r}"
            )
        validate_int_bounds(
            "max_placement_attempts", self.max_placement_attempts, min_val=1
        )

        cell_arr = np.asarray(slab.cell.array, dtype=float)
        in_plane = [i for i in range(3) if i != self.surface_normal_axis]
        cross_norm = float(
            np.linalg.norm(np.cross(cell_arr[in_plane[0]], cell_arr[in_plane[1]]))
        )
        vol = abs(float(np.linalg.det(cell_arr)))
        if cross_norm > 1e-12 and vol > 1e-12:
            cell_height = vol / cross_norm
        else:
            cell_height = abs(
                float(cell_arr[self.surface_normal_axis, self.surface_normal_axis])
            )
        slab_axis_coords = slab.get_positions()[:, self.surface_normal_axis]
        slab_thickness = (
            float(np.max(slab_axis_coords) - np.min(slab_axis_coords))
            if len(slab_axis_coords) > 1
            else 0.0
        )
        vacuum_gap = cell_height - slab_thickness
        per_side_vacuum = 0.5 * vacuum_gap
        if self.adsorption_height_max is not None:
            ads_h = float(self.adsorption_height_max)
            ads_h_label = "adsorption_height_max"
        elif self.adsorption_height_min is not None:
            ads_h = float(self.adsorption_height_min)
            ads_h_label = "adsorption_height_min"
        else:
            ads_h = 0.0
            ads_h_label = ""
        effective_side_clearance = per_side_vacuum - ads_h
        if per_side_vacuum < _MIN_RECOMMENDED_VACUUM_GAP_A:
            logger.warning(
                "Slab per-side vacuum gap along axis %d (%.2f Å per side / %.2f Å total; "
                "cell=%.2f Å, slab=%.2f Å) might be too small to prevent periodic "
                "interaction across the gap",
                self.surface_normal_axis,
                per_side_vacuum,
                vacuum_gap,
                cell_height,
                slab_thickness,
            )
        elif ads_h > 0.0 and effective_side_clearance < _MIN_RECOMMENDED_VACUUM_GAP_A:
            logger.warning(
                "Remaining per-side vacuum clearance along axis %d above %s=%.2f Å "
                "is %.2f Å (%.2f Å total; cell=%.2f Å, slab=%.2f Å); "
                "deposited clusters or adsorbates may crowd the periodic cell boundary.",
                self.surface_normal_axis,
                ads_h_label,
                ads_h,
                effective_side_clearance,
                vacuum_gap - ads_h,
                cell_height,
                slab_thickness,
            )

        validate_slab_layer_policy(
            fix_all_slab_atoms=self.fix_all_slab_atoms,
            n_fix_bottom_slab_layers=self.n_fix_bottom_slab_layers,
            n_relax_top_slab_layers=self.n_relax_top_slab_layers,
        )
        if (
            self.n_relax_top_slab_layers is not None
            or self.n_fix_bottom_slab_layers is not None
        ):
            n_detected_layers = detect_slab_layer_count(
                slab.get_positions(),
                self.surface_normal_axis,
                threshold=self.layer_cluster_threshold_ang,
            )
            validate_slab_layer_count_bounds(
                n_detected_layers,
                n_relax_top_slab_layers=self.n_relax_top_slab_layers,
                n_fix_bottom_slab_layers=self.n_fix_bottom_slab_layers,
            )


def full_adsorbate_slab_composition(
    adsorbate: list[str], surface_config: SurfaceSystemConfig
) -> list[str]:
    """Return slab chemical symbols first, then the adsorbate symbols."""
    return list(surface_config.slab.get_chemical_symbols()) + list(adsorbate)
