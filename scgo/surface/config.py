"""Configuration for cluster-on-surface (adsorbate + slab) workflows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from ase import Atoms

from scgo.constants import DEFAULT_MAX_HIERARCHICAL_ATTEMPTS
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
    format_connectivity_factor,
    normalize_connectivity_factor,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.validation import (
    validate_in_range,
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
    pbc = np.asarray(slab.pbc, dtype=bool).copy()
    for axis in (i for i in range(3) if i != surface_normal_axis):
        pbc[axis] = bool(pbc[axis]) and float(np.linalg.norm(slab.cell[axis])) > 1e-8
    old = tuple(bool(x) for x in slab.pbc)
    pbc[surface_normal_axis] = False
    slab.pbc = pbc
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
    cluster_init_vacuum: float = 8.0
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
        if self.max_placement_attempts < 1:
            raise SCGOValidationError(
                f"max_placement_attempts must be >= 1, got {self.max_placement_attempts}"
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
        if vacuum_gap < 6.0:
            logger.warning(
                "Slab vacuum gap along axis %d (%.2f Å; cell=%.2f Å, slab=%.2f Å) "
                "might be too small to prevent periodic interaction across the gap",
                self.surface_normal_axis,
                vacuum_gap,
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


def make_surface_config(
    slab: Atoms,
    *,
    name: str = DEFAULT_SURFACE_NAME,
    adsorption_height_min: float | None = None,
    adsorption_height_max: float | None = None,
    fix_all_slab_atoms: bool = True,
    comparator_use_mic: bool = True,
    max_placement_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    layer_cluster_threshold_ang: float | str | None = "auto",
    **kwargs: Any,
) -> SurfaceSystemConfig:
    """Build a :class:`~scgo.surface.config.SurfaceSystemConfig` from an arbitrary ASE slab.

    Leaving ``adsorption_height_min`` / ``adsorption_height_max`` as ``None``
    derives non-clashing contact heights analytically from covalent radii;
    explicit Ångström overrides are intersected with the physical contact window.
    Additional keyword arguments are forwarded to :class:`~scgo.surface.config.SurfaceSystemConfig`.
    """
    return SurfaceSystemConfig(
        slab=slab,
        name=name,
        adsorption_height_min=adsorption_height_min,
        adsorption_height_max=adsorption_height_max,
        fix_all_slab_atoms=fix_all_slab_atoms,
        comparator_use_mic=comparator_use_mic,
        max_placement_attempts=max_placement_attempts,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        **kwargs,
    )


def describe_surface_config(cfg: SurfaceSystemConfig) -> str:
    """Summarize key surface/deposition fields for logging and provenance."""
    cf_str = format_connectivity_factor(
        cast(NormalizedConnectivityFactor, cfg.structure_connectivity_factor)
    )
    return (
        f"SurfaceSystemConfig(name={cfg.name!r}, n_slab={len(cfg.slab)}, "
        f"adsorption_height=({cfg.adsorption_height_min}, {cfg.adsorption_height_max}), "
        f"surface_normal_axis={cfg.surface_normal_axis}, "
        f"fix_all_slab_atoms={cfg.fix_all_slab_atoms}, "
        f"n_fix_bottom_slab_layers={cfg.n_fix_bottom_slab_layers}, "
        f"n_relax_top_slab_layers={cfg.n_relax_top_slab_layers}, "
        f"comparator_use_mic={cfg.comparator_use_mic}, "
        f"cluster_init_vacuum={cfg.cluster_init_vacuum}, init_mode={cfg.init_mode!r}, "
        f"max_placement_attempts={cfg.max_placement_attempts}, "
        f"structure_connectivity_factor={cf_str}, "
        f"defect_bias_probability={cfg.defect_bias_probability}, "
        f"layer_cluster_threshold_ang={cfg.layer_cluster_threshold_ang!r})"
    )


def full_adsorbate_slab_composition(
    adsorbate: list[str], surface_config: SurfaceSystemConfig
) -> list[str]:
    """Return slab chemical symbols first, then the adsorbate symbols."""
    return list(surface_config.slab.get_chemical_symbols()) + list(adsorbate)


def adsorption_energy(
    e_adsorbate_slab: float,
    e_slab: float,
    e_isolated_cluster: float,
) -> float:
    """Classical adsorption energy: ``E(ads+slab) - E(slab) - E(cluster)``."""
    return e_adsorbate_slab - e_slab - e_isolated_cluster
