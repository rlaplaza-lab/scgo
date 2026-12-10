"""ASE / TorchSim constraints that keep a core inside a target point group."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixConstraint

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    _validate_tol,
    resolve_core_bounds,
)
from scgo.symmetry.policy import normalize_point_group
from scgo.system_types.composition import AdsorbateDefinition

logger = logging.getLogger(__name__)

__all__ = [
    "PointGroupProjection",
    "attach_point_group_constraint",
    "strip_point_group_constraints",
]


def _project_core_positions_and_forces(
    zs: list[int],
    positions: np.ndarray,
    point_group: str,
    *,
    tol: float,
    forces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Return projected ``(positions, forces)`` or ``None`` if the group is lost."""
    import molsymm

    pg = normalize_point_group(point_group)
    if pg is None:
        return None
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        return None
    pos = np.asarray(positions, dtype=np.float64)
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or pos.shape[0] != len(zs)
        or not np.all(np.isfinite(pos))
    ):
        return None
    f_arg: np.ndarray | None = None
    if forces is not None:
        f_arr = np.asarray(forces, dtype=np.float64)
        if f_arr.shape != pos.shape or not np.all(np.isfinite(f_arr)):
            return None
        f_arg = np.asfortranarray(f_arr, dtype=np.float64)
    try:
        out = molsymm.symmetrize(
            zs,
            np.asfortranarray(pos, dtype=np.float64),
            pg,
            forces=f_arg,
            primary=tol_f,
        )
    except RuntimeError:
        return None
    xyz = np.asarray(out.positions, dtype=np.float64)
    if forces is None:
        return xyz, None
    forced = out.forces
    if forced is None:
        return xyz, None
    return xyz, np.asarray(forced, dtype=np.float64)


class PointGroupProjection(FixConstraint):
    """Project core positions and forces onto ``point_group`` each optimizer step.

    When a proposed step leaves the group (molsymm can no longer select the
    target), the step is rejected by restoring the previous core positions.
    """

    def __init__(
        self,
        atoms: Atoms,
        point_group: str,
        *,
        tol: float = 1e-3,
        n_slab: int = 0,
        n_core: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
    ) -> None:
        pg = normalize_point_group(point_group)
        if pg is None:
            raise SCGOValidationError("PointGroupProjection requires a point group.")
        tol_f = _validate_tol(tol)
        start, end = resolve_core_bounds(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        self.point_group = pg
        self.tol = tol_f
        self.core_start = int(start)
        self.core_end = int(end)
        if end <= start:
            self._zs = []
            return
        core = atoms[start:end]
        self._zs = _atomic_numbers_from_atoms(core)
        projected = _project_core_positions_and_forces(
            self._zs,
            core.get_positions(),
            self.point_group,
            tol=self.tol,
        )
        if projected is None:
            raise SCGOValidationError(
                f"Cannot attach PointGroupProjection: geometry does not support "
                f"{self.point_group!r}."
            )
        pos = atoms.get_positions()
        pos[start:end] = projected[0]
        atoms.set_positions(pos, apply_constraint=False)

    def get_removed_dof(self, atoms: Atoms) -> int:  # noqa: ARG002
        # Group-dependent; report 0 so ASE does not mis-scale step sizes.
        return 0

    def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
        start, end = self.core_start, self.core_end
        if end <= start:
            return
        proposed = np.asarray(new[start:end], dtype=np.float64)
        projected = _project_core_positions_and_forces(
            self._zs, proposed, self.point_group, tol=self.tol
        )
        if projected is None:
            new[start:end] = atoms.positions[start:end]
            return
        new[start:end] = projected[0]

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        start, end = self.core_start, self.core_end
        if end <= start:
            return
        core_pos = np.asarray(atoms.positions[start:end], dtype=np.float64)
        core_f = np.asarray(forces[start:end], dtype=np.float64)
        projected = _project_core_positions_and_forces(
            self._zs,
            core_pos,
            self.point_group,
            tol=self.tol,
            forces=core_f,
        )
        if projected is None or projected[1] is None:
            logger.warning(
                "PointGroupProjection(%s) lost group during force projection; "
                "zeroing core forces.",
                self.point_group,
            )
            forces[start:end] = 0.0
            return
        forces[start:end] = projected[1]

    def index_shuffle(self, atoms: Atoms, _ind):  # noqa: ARG002
        raise NotImplementedError(
            "PointGroupProjection does not support atom reordering."
        )

    def todict(self) -> dict[str, Any]:
        raise NotImplementedError(
            "PointGroupProjection does not support todict(); call "
            "strip_point_group_constraints() before serializing."
        )


def attach_point_group_constraint(
    atoms: Atoms,
    *,
    point_group: str | None,
    tol: float = 1e-3,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> bool:
    """Attach :class:`PointGroupProjection` when ``point_group`` is set.

    Returns True when a constraint was attached. Existing constraints are kept.
    """
    pg = normalize_point_group(point_group)
    if pg is None:
        return False
    existing = list(atoms.constraints)
    kept = [c for c in existing if not isinstance(c, PointGroupProjection)]
    if len(kept) != len(existing):
        atoms.set_constraint(kept)
    try:
        constraint = PointGroupProjection(
            atoms,
            pg,
            tol=tol,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
    except Exception:
        if len(kept) != len(existing):
            atoms.set_constraint(existing)
        raise
    atoms.set_constraint([*kept, constraint])
    return True


def strip_point_group_constraints(atoms: Atoms) -> bool:
    """Remove :class:`PointGroupProjection` (ASE DB cannot deserialize it).

    Returns True when at least one such constraint was removed. Call after
    local relaxation and before writing candidates to an ASE/ase-ga database.
    """
    existing = list(atoms.constraints)
    kept = [c for c in existing if not isinstance(c, PointGroupProjection)]
    if len(kept) == len(existing):
        return False
    atoms.set_constraint(kept)
    return True
