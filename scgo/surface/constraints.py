"""ASE constraints for slab + adsorbate systems."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import (
    _LAYER_CLUSTER_THRESHOLD_ANG,
    resolve_slab_mobile_or_fixed_indices,
)
from scgo.surface.validation import validate_surface_config_slab_prefix


def _replace_slab_fixatoms(atoms: Atoms, fix_indices: list[int] | None) -> None:
    """Replace ``FixAtoms`` while preserving other constraints (e.g. FixBondLengths)."""
    kept = [c for c in (atoms.constraints or []) if not isinstance(c, FixAtoms)]
    if fix_indices:
        kept.append(FixAtoms(indices=fix_indices))
    atoms.set_constraint(kept)


def attach_slab_constraints(
    atoms: Atoms,
    n_slab: int,
    *,
    fix_all_slab_atoms: bool,
    n_fix_bottom_slab_layers: int | None,
    n_relax_top_slab_layers: int | None = None,
    surface_normal_axis: int,
    layer_cluster_threshold_ang: float = _LAYER_CLUSTER_THRESHOLD_ANG,
    reference_slab_positions: np.ndarray | None = None,
) -> None:
    """Attach ``FixAtoms`` for slab atoms; preserve non-``FixAtoms`` constraints.

    Existing ``FixAtoms`` are removed and replaced. Other constraints (e.g.
    adsorbate ``FixBondLengths``) are kept.

    To relax only the top N slab layers (typical surface region), either set
    ``n_relax_top_slab_layers=N`` or fix the bottom ``L - N`` layers via
    ``n_fix_bottom_slab_layers`` (``L`` = distinct slab layers along the normal).

    Args:
        atoms: Combined slab + adsorbate system (slab indices ``0 .. n_slab-1``).
        n_slab: Number of slab atoms.
        fix_all_slab_atoms: Fix every slab atom.
        n_fix_bottom_slab_layers: If ``fix_all_slab_atoms`` is False and this is
            set, fix only bottom layers (among slab atoms only). Mutually
            exclusive with ``n_relax_top_slab_layers`` at the config level.
        n_relax_top_slab_layers: If ``fix_all_slab_atoms`` is False and this is
            set, fix all slab atoms except those in the top N distinct layers.
        surface_normal_axis: Cartesian axis for layer grouping.
        layer_cluster_threshold_ang: Layer clustering threshold along
            ``surface_normal_axis`` (Å).
        reference_slab_positions: Optional ``(>= n_slab, 3)`` reference slab
            positions (e.g. from ``config.slab``) used to assign layer
            membership so buckled top-layer atoms on relaxed/NEB structures do
            not distort layer grouping.

    Raises:
        SCGOValidationError: If ``n_slab`` is negative or exceeds ``len(atoms)``,
            if layer counts are non-positive, if both ``n_fix_bottom_slab_layers``
            and ``n_relax_top_slab_layers`` are set, or if
            ``reference_slab_positions`` has an invalid shape.
    """
    if n_slab < 0:
        raise SCGOValidationError(
            f"attach_slab_constraints: n_slab must be >= 0, got {n_slab}"
        )
    if n_slab > len(atoms):
        raise SCGOValidationError(
            f"attach_slab_constraints: n_slab={n_slab} exceeds len(atoms)={len(atoms)}"
        )
    if n_relax_top_slab_layers is not None and n_relax_top_slab_layers <= 0:
        raise SCGOValidationError(
            "attach_slab_constraints: n_relax_top_slab_layers must be >= 1, "
            f"got {n_relax_top_slab_layers}"
        )
    if n_fix_bottom_slab_layers is not None and n_fix_bottom_slab_layers <= 0:
        raise SCGOValidationError(
            "attach_slab_constraints: n_fix_bottom_slab_layers must be >= 1, "
            f"got {n_fix_bottom_slab_layers}"
        )
    if n_relax_top_slab_layers is not None and n_fix_bottom_slab_layers is not None:
        raise SCGOValidationError(
            "attach_slab_constraints: use at most one of "
            "n_fix_bottom_slab_layers and n_relax_top_slab_layers"
        )

    if n_slab == 0:
        _replace_slab_fixatoms(atoms, None)
        return

    if fix_all_slab_atoms:
        _replace_slab_fixatoms(atoms, list(range(n_slab)))
        return

    if reference_slab_positions is not None:
        ref_pos = np.asarray(reference_slab_positions, dtype=float)
        if ref_pos.ndim != 2 or ref_pos.shape[1] != 3 or len(ref_pos) < n_slab:
            raise SCGOValidationError(
                "attach_slab_constraints: reference_slab_positions must have shape "
                f"(>= {n_slab}, 3), got {ref_pos.shape}"
            )
        slab_positions = ref_pos[:n_slab]
    else:
        slab_positions = atoms.get_positions()[:n_slab]

    if n_relax_top_slab_layers is not None:
        fixed, _mobile = resolve_slab_mobile_or_fixed_indices(
            np.asarray(slab_positions),
            surface_normal_axis,
            n_relax_top_slab_layers=n_relax_top_slab_layers,
            threshold=layer_cluster_threshold_ang,
        )
        fix_idx = sorted(fixed)
        _replace_slab_fixatoms(atoms, fix_idx or None)
        return

    if n_fix_bottom_slab_layers is None:
        _replace_slab_fixatoms(atoms, None)
        return

    fixed, _mobile = resolve_slab_mobile_or_fixed_indices(
        np.asarray(slab_positions),
        surface_normal_axis,
        n_fix_bottom_slab_layers=n_fix_bottom_slab_layers,
        threshold=layer_cluster_threshold_ang,
    )
    _replace_slab_fixatoms(atoms, sorted(fixed))


def attach_slab_constraints_from_surface_config(
    atoms: Atoms,
    config: SurfaceSystemConfig,
    layer_cluster_threshold_ang: float = _LAYER_CLUSTER_THRESHOLD_ANG,
) -> None:
    """Apply the ``config`` slab ``FixAtoms`` policy to ``atoms``.

    Use this (or pass ``surface_config`` into :func:`~scgo.ts_search.run_transition_state_search`) so
    NEB endpoints match the slab freezing used during global optimization and
    local relaxation (``fix_all_slab_atoms``, layer-relax modes,
    ``surface_normal_axis``).

    Layer membership is resolved from the unrelaxed ``config.slab`` template
    positions so buckled top-layer atoms on relaxed or NEB structures do not
    cause the rest of the top layer to be frozen.

    Raises:
        SCGOValidationError: If ``atoms`` does not start with ``config.slab``'s
            chemical symbols in order.
    """
    validate_surface_config_slab_prefix(atoms, config)
    attach_slab_constraints(
        atoms,
        len(config.slab),
        fix_all_slab_atoms=config.fix_all_slab_atoms,
        n_fix_bottom_slab_layers=config.n_fix_bottom_slab_layers,
        n_relax_top_slab_layers=config.n_relax_top_slab_layers,
        surface_normal_axis=config.surface_normal_axis,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        reference_slab_positions=config.slab.get_positions(),
    )


def surface_slab_constraint_summary(config: SurfaceSystemConfig) -> dict[str, Any]:
    """JSON-safe snapshot of slab fixing (no embedded :class:`~ase.Atoms` slab)."""
    return {
        "n_slab_atoms": len(config.slab),
        "surface_normal_axis": config.surface_normal_axis,
        "fix_all_slab_atoms": config.fix_all_slab_atoms,
        "n_fix_bottom_slab_layers": config.n_fix_bottom_slab_layers,
        "n_relax_top_slab_layers": config.n_relax_top_slab_layers,
    }
