"""Spherical solid-angle packing feasibility checks for adsorbate placement."""

from __future__ import annotations

from collections.abc import Sequence
from math import asin, cos, floor, pi

import numpy as np
from ase import Atoms

from scgo.cluster_adsorbate.helpers import validate_anchor_index
from scgo.constants import SIMPLE_CUBIC_PACKING_FRACTION
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    covalent_radii_array,
    get_covalent_radius,
    get_vdw_radius,
)
from scgo.utils.validation import validation_context_prefix

# Tammes spherical-cap packing efficiency on S^2 (covers tetrahedral N=4 at ~0.84
# down to multi-ligand coordination shells around ~0.78).
_SPHERICAL_CAP_PACKING_EFFICIENCY: float = 0.82
_CORE_PACKING_FRACTION: float = SIMPLE_CUBIC_PACKING_FRACTION
_STERIC_VDW_SCALE: float = 0.80
_MIN_SIN_THETA: float = 0.15
_MAX_SIN_THETA: float = 0.96
_ADSORBATE_ONLY_PACKING_EFFICIENCY: float = 0.55
_ADSORBATE_ONLY_MAX_DIAMETER_A: float = 60.0
_FALLBACK_FRAGMENT_ANCHOR_RADIUS_A: float = 0.70
_FALLBACK_FRAGMENT_LAT_RADIUS_A: float = 1.20
_AGNOSTIC_ANCHOR_RADIUS_A: float = 0.65
_AGNOSTIC_LAT_BASE_A: float = 1.05
_AGNOSTIC_LAT_SLOPE_A: float = 0.18
_AGNOSTIC_LAT_EXPONENT: float = 0.75
_MIN_CORE_SITE_CAPACITY: int = 2


def estimate_fragment_footprint_radius(fragment: Atoms, anchor_index: int = 0) -> float:
    """Estimate total bounding separation radius (Å) for placing a rigid fragment."""
    if len(fragment) == 0:
        return 0.0
    anchor_int = validate_anchor_index(anchor_index, label="anchor_index")
    if anchor_int >= len(fragment):
        raise SCGOValidationError(
            f"anchor_index={anchor_int} invalid for fragment with {len(fragment)} atoms"
        )
    pos = fragment.get_positions()
    anchor = pos[anchor_int]
    max_extent = float(np.max(np.linalg.norm(pos - anchor, axis=1)))
    symbols = fragment.get_chemical_symbols()
    vdw_pad = max(get_vdw_radius(s) for s in symbols)
    return max_extent + vdw_pad


def _estimate_lateral_steric_radius(fragment: Atoms, anchor_index: int = 0) -> float:
    """Estimate lateral radius perpendicular to the radial anchor->substituent axis."""
    if len(fragment) == 0:
        return 0.0
    symbols = fragment.get_chemical_symbols()
    pos = fragment.get_positions()
    anchor = pos[int(anchor_index)]
    rel = pos - anchor
    dists = np.linalg.norm(rel, axis=1)
    if len(fragment) == 1 or float(np.max(dists)) <= 1e-8:
        return _STERIC_VDW_SCALE * get_vdw_radius(symbols[int(anchor_index)])

    # Outward axis is the mean unit vector from anchor to non-zero atoms
    nonzero = dists > 1e-8
    unit_vecs = rel[nonzero] / dists[nonzero, None]
    mean_dir = np.sum(unit_vecs, axis=0)
    dir_norm = float(np.linalg.norm(mean_dir))
    axis = mean_dir / dir_norm if dir_norm > 1e-6 else unit_vecs[0]

    # Lateral offset perpendicular to outward binding axis + clash radius
    proj = (rel @ axis)[:, None] * axis[None, :]
    perp = np.linalg.norm(rel - proj, axis=1)
    atom_steric = np.array(
        [_STERIC_VDW_SCALE * get_vdw_radius(s) for s in symbols], dtype=float
    )
    return float(np.max(perp + atom_steric))


def estimate_core_site_capacity(
    core_symbols: Sequence[str],
    adsorbate_fragments: Sequence[Atoms] | None = None,
    adsorbate_fragment_lengths: Sequence[int] | None = None,
    *,
    anchor_index: int | None = 0,
) -> int:
    """Estimate maximum non-clashing ligand capacity via spherical solid-angle packing."""
    n_core = len(core_symbols)
    if n_core <= 0:
        return 0
    core_radii = covalent_radii_array(core_symbols)
    r_core_rms = float(np.sqrt(np.mean(np.square(core_radii))))
    r_core_sphere = r_core_rms * ((n_core / _CORE_PACKING_FRACTION) ** (1.0 / 3.0))

    raw_anchor = (
        0
        if anchor_index is None
        else validate_anchor_index(anchor_index, label="anchor_index")
    )
    if adsorbate_fragments is not None and len(adsorbate_fragments) > 0:
        anchor_radii = []
        lat_radii = []
        for frag in adsorbate_fragments:
            if len(frag) <= 0:
                continue
            eff_idx = raw_anchor if raw_anchor < len(frag) else 0
            anchor_radii.append(
                get_covalent_radius(frag.get_chemical_symbols()[eff_idx])
            )
            lat_radii.append(_estimate_lateral_steric_radius(frag, eff_idx))
        r_anchor = (
            float(np.mean(anchor_radii))
            if anchor_radii
            else _FALLBACK_FRAGMENT_ANCHOR_RADIUS_A
        )
        r_lat = (
            float(np.mean(lat_radii)) if lat_radii else _FALLBACK_FRAGMENT_LAT_RADIUS_A
        )
    else:
        # Geometry-agnostic fallback from fragment atom counts
        lengths = (
            [max(1, int(x)) for x in adsorbate_fragment_lengths if int(x) > 0]
            if adsorbate_fragment_lengths
            else [1]
        )
        mean_len = float(np.mean(lengths))
        r_anchor = _AGNOSTIC_ANCHOR_RADIUS_A
        # Monatomic/linear small ligands pack compactly; branched polyatomics subtend wider cones
        r_lat = (
            _AGNOSTIC_LAT_BASE_A
            + _AGNOSTIC_LAT_SLOPE_A * max(0.0, mean_len - 1.0) ** _AGNOSTIC_LAT_EXPONENT
        )

    r_shell = r_core_sphere + r_anchor
    # Two tangent spherical caps of lateral radius r_lat on sphere r_shell meet
    # at chord 2 * r_shell * sin(theta) = 2 * r_lat => sin(theta) = r_lat / r_shell.
    sin_theta = min(_MAX_SIN_THETA, max(_MIN_SIN_THETA, r_lat / max(r_shell, 1e-6)))
    theta = asin(sin_theta)
    omega = max(1e-6, 2.0 * pi * (1.0 - cos(theta)))
    raw_cap = floor((4.0 * pi * _SPHERICAL_CAP_PACKING_EFFICIENCY) / omega)
    return max(_MIN_CORE_SITE_CAPACITY, raw_cap)


def validate_adsorbate_placement_feasibility(
    core_symbols: Sequence[str],
    adsorbate_fragment_lengths: Sequence[int],
    adsorbate_fragments: Sequence[Atoms] | None = None,
    *,
    anchor_index: int | None = 0,
    context: str = "",
) -> None:
    """Raise :class:`~scgo.exceptions.SCGOValidationError` when fragment solid angle exceeds core surface capacity."""
    prefix = validation_context_prefix(context)
    lengths = [n for n in (int(x) for x in adsorbate_fragment_lengths) if n > 0]
    n_frags = len(lengths)
    if n_frags == 0:
        return

    n_core = len(core_symbols)
    raw_anchor = (
        0
        if anchor_index is None
        else validate_anchor_index(anchor_index, label=f"{prefix}anchor_index")
    )

    if n_core == 0:
        if n_frags == 1:
            return
        if adsorbate_fragments is not None and len(adsorbate_fragments) == n_frags:
            lat_radii = [
                _estimate_lateral_steric_radius(
                    frag,
                    raw_anchor if raw_anchor < len(frag) else 0,
                )
                for frag in adsorbate_fragments
            ]
            # 2D packing disk diameter needed for n_frags lateral footprints
            total_area = sum(pi * (r**2) for r in lat_radii)
            equiv_diameter = 2.0 * float(
                np.sqrt(total_area / (_ADSORBATE_ONLY_PACKING_EFFICIENCY * pi))
            )
            if equiv_diameter > _ADSORBATE_ONLY_MAX_DIAMETER_A:
                raise SCGOValidationError(
                    f"{prefix}adsorbate-only system with {n_frags} fragments appears "
                    f"too extended for reliable placement (packing diameter {equiv_diameter:.1f} Å)."
                )
        return

    capacity = estimate_core_site_capacity(
        core_symbols,
        adsorbate_fragments=(
            adsorbate_fragments
            if adsorbate_fragments is not None and len(adsorbate_fragments) == n_frags
            else None
        ),
        adsorbate_fragment_lengths=lengths,
        anchor_index=anchor_index,
    )
    if n_frags > capacity:
        raise SCGOValidationError(
            f"{prefix}cannot place {n_frags} adsorbate fragments on a core with "
            f"{n_core} atoms: heuristic site capacity is about {capacity}."
        )
