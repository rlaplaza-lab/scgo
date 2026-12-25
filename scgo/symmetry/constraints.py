"""ASE / TorchSim constraints that keep a core inside a target point group.

Uses a cached orthogonal group representation ``{(R_g, pi_g)}`` built once via
``molsymm`` at attachment time and evaluates exact linear Reynolds projection
on positions and forces without per-step FFI calls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixConstraint

from scgo.constants import (
    DEFAULT_SYMMETRY_TOL,
    ORBIT_OFF_DIAG_MIN_A,
    orbit_off_manifold_threshold,
)
from scgo.exceptions import SCGOValidationError
from scgo.symmetry._frames import (
    match_operation_atoms,
    principal_axis,
    world_group_ops_and_center,
)
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    _select_point_group_on_analysis,
    _validate_tol,
    resolve_core_bounds,
)
from scgo.symmetry.policy import contains_required_point_group, normalize_point_group
from scgo.system_types.composition import AdsorbateDefinition

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_ASYMMETRIC_STEP_A",
    "MIN_ORBIT_SEPARATION_A",
    "ORBIT_OFF_DIAG_MIN_A",
    "PointGroupProjection",
    "PointGroupRepresentation",
    "attach_point_group_constraint",
    "build_point_group_representation",
    "strip_point_group_constraints",
]

# Maximum per-atom asymmetric jump accepted by adjust_positions before rejecting
# an unphysical teleportation step, and maximum off-manifold drift tolerated on
# externally modified positions in adjust_forces.
MAX_ASYMMETRIC_STEP_A: float = 0.5
MIN_ORBIT_SEPARATION_A: float = 1e-4


@dataclass(frozen=True)
class PointGroupRepresentation:
    """Cached orthogonal representation ``{(R_g, pi_g)}`` for linear Reynolds projection."""

    point_group: str
    n_atoms: int
    ops: np.ndarray  # (G, 3, 3) float64 orthogonal matrices in world frame
    perms: np.ndarray  # (G, N) int64 atom index permutations
    center: np.ndarray  # (3,) float64 world-frame symmetry origin
    removed_dof: int

    def project_positions(self, positions: np.ndarray) -> np.ndarray:
        """Apply ``P_G(X)_i = c + (1/|G|) sum_g (X_{pi_g(i)} - c) R_g^T``."""
        pos = np.asarray(positions, dtype=np.float64)
        if self.n_atoms == 0:
            return pos.copy()
        rel = pos - self.center[None, :]
        gathered = rel[self.perms]  # (G, N, 3)
        transformed = np.einsum("gni,gji->gnj", gathered, self.ops)
        return self.center[None, :] + transformed.mean(axis=0)

    def project_forces(self, forces: np.ndarray) -> np.ndarray:
        """Apply ``P_G(F)_i = (1/|G|) sum_g F_{pi_g(i)} R_g^T``."""
        f_arr = np.asarray(forces, dtype=np.float64)
        if self.n_atoms == 0:
            return f_arr.copy()
        gathered = f_arr[self.perms]  # (G, N, 3)
        transformed = np.einsum("gni,gji->gnj", gathered, self.ops)
        return transformed.mean(axis=0)


def _compute_removed_dof(ops: np.ndarray, perms: np.ndarray, n_atoms: int) -> int:
    """Exact constrained DOFs ``3N - tr(P_G)`` from group character trace."""
    if n_atoms <= 0 or len(ops) == 0:
        return 0
    g_order = len(ops)
    idx = np.arange(n_atoms, dtype=perms.dtype)[None, :]
    fixed_counts = np.sum(perms == idx, axis=1).astype(np.float64)  # (G,)
    traces = np.trace(ops, axis1=1, axis2=2)  # (G,)
    active_dof = round(float(np.sum(fixed_counts * traces) / g_order))
    active_dof = max(0, min(3 * n_atoms, active_dof))
    return 3 * n_atoms - active_dof


def _linear_group_representation(
    zs: list[int],
    sym_pos: np.ndarray,
    pg: str,
    tol: float,
) -> PointGroupRepresentation | None:
    """Exact 2-op (`Cinfv`) or 4-op (`Dinfh`) orthogonal projector along molecular axis."""
    n = len(zs)
    center = sym_pos.mean(axis=0)
    rel = sym_pos - center[None, :]
    if n <= 1:
        u_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        u_hat_cand = principal_axis(sym_pos)
        if u_hat_cand is None:
            return None
        u_hat = u_hat_cand
        perp = rel - (rel @ u_hat)[:, None] * u_hat[None, :]
        if float(np.max(np.linalg.norm(perp, axis=1))) > max(2.0 * tol, 1e-6):
            return None

    eye = np.eye(3, dtype=np.float64)
    r_c2 = 2.0 * np.outer(u_hat, u_hat) - eye
    id_perm = np.arange(n, dtype=np.int64)

    if pg == "Cinfv":
        ops = np.stack([eye, r_c2], axis=0)
        perms = np.stack([id_perm, id_perm], axis=0)
        return PointGroupRepresentation(
            point_group=pg,
            n_atoms=n,
            ops=ops,
            perms=perms,
            center=center,
            removed_dof=_compute_removed_dof(ops, perms, n),
        )

    # Dinfh: also include inversion -I and mirror -R_c2 = I - 2 u u^T
    inv_perm = match_operation_atoms(
        zs, rel, -eye, max(5.0 * tol, 1e-6), require_bijection=True
    )
    if inv_perm is None:
        return None
    ops = np.stack([eye, r_c2, -eye, -r_c2], axis=0)
    perms = np.stack([id_perm, id_perm, inv_perm, inv_perm], axis=0)
    return PointGroupRepresentation(
        point_group=pg,
        n_atoms=n,
        ops=ops,
        perms=perms,
        center=center,
        removed_dof=_compute_removed_dof(ops, perms, n),
    )


def build_point_group_representation(
    zs: list[int],
    positions: np.ndarray,
    point_group: str,
    *,
    tol: float,
) -> tuple[PointGroupRepresentation, np.ndarray] | None:
    """Validate ``positions`` against ``point_group`` once and cache ``(rep, sym_pos)``."""
    import molsymm

    pg = normalize_point_group(point_group)
    if pg is None:
        return None
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        return None
    pos = np.asarray(positions, dtype=np.float64)
    n = len(zs)
    if pos.ndim != 2 or pos.shape != (n, 3) or not np.all(np.isfinite(pos)):
        return None
    if n == 0:
        empty_rep = PointGroupRepresentation(
            point_group=pg,
            n_atoms=0,
            ops=np.eye(3, dtype=np.float64)[None, :, :],
            perms=np.zeros((1, 0), dtype=np.int64),
            center=np.zeros(3, dtype=np.float64),
            removed_dof=0,
        )
        return empty_rep, pos.copy()

    if pg == "C1" or (pg == "Kh" and n == 1):
        ops = np.eye(3, dtype=np.float64)[None, :, :]
        perms = np.arange(n, dtype=np.int64)[None, :]
        rep = PointGroupRepresentation(
            point_group=pg,
            n_atoms=n,
            ops=ops,
            perms=perms,
            center=pos.mean(axis=0),
            removed_dof=0,
        )
        return rep, pos.copy()

    try:
        out = molsymm.symmetrize(
            zs,
            np.asfortranarray(pos, dtype=np.float64),
            pg,
            primary=tol_f,
        )
    except RuntimeError:
        # Linear cores (Dinfh / Cinfv) legitimately contain finite axial subgroups
        # (e.g. D2h, C2v) that molsymm.symmetrize omits from its subgroup table.
        # Fall back to the linear group's projection representation when valid.
        try:
            lin_analysis = molsymm.analyze(
                zs,
                np.asfortranarray(pos, dtype=np.float64),
                primary=tol_f,
            )
            det_lin = normalize_point_group(str(lin_analysis.point_group))
        except RuntimeError:
            return None
        if det_lin in ("Cinfv", "Dinfh") and contains_required_point_group(det_lin, pg):
            lin_rep = _linear_group_representation(zs, pos, det_lin, tol_f)
            if lin_rep is not None:
                return lin_rep, lin_rep.project_positions(pos)
        return None
    sym_pos = np.asarray(out.positions, dtype=np.float64)

    if pg in ("Cinfv", "Dinfh"):
        lin_rep = _linear_group_representation(zs, sym_pos, pg, tol_f)
        if lin_rep is None:
            return None
        return lin_rep, sym_pos

    try:
        analysis = molsymm.analyze(
            zs,
            np.asfortranarray(sym_pos, dtype=np.float64),
            primary=tol_f,
        )
    except RuntimeError:
        return None

    detected = normalize_point_group(str(analysis.point_group))
    if detected in ("Cinfv", "Dinfh") and contains_required_point_group(detected, pg):
        lin_rep = _linear_group_representation(zs, sym_pos, detected, tol_f)
        if lin_rep is not None:
            return lin_rep, lin_rep.project_positions(sym_pos)
        return None

    try:
        _select_point_group_on_analysis(analysis, pg)
    except (RuntimeError, SCGOValidationError):
        return None

    ops, center = world_group_ops_and_center(analysis, sym_pos)
    rel = sym_pos - center[None, :]
    perm_tol = max(5.0 * tol_f, 1e-6)
    perms_list: list[np.ndarray] = []
    for r_w in ops:
        perm = match_operation_atoms(zs, rel, r_w, perm_tol, require_bijection=True)
        if perm is None:
            return None
        perms_list.append(perm)
    if not perms_list:
        return None

    perms = np.stack(perms_list, axis=0)
    rep = PointGroupRepresentation(
        point_group=pg,
        n_atoms=n,
        ops=ops,
        perms=perms,
        center=center,
        removed_dof=_compute_removed_dof(ops, perms, n),
    )
    return rep, sym_pos


def _has_collapsed_orbit(projected: np.ndarray) -> bool:
    """True when >=2 atoms collapse onto virtually identical coordinates."""
    if len(projected) < 2:
        return False
    diff = projected[:, None, :] - projected[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    np.fill_diagonal(dist_sq, np.inf)
    return bool(np.min(dist_sq) < MIN_ORBIT_SEPARATION_A**2)


class PointGroupProjection(FixConstraint):
    """Project core positions and forces onto ``point_group`` via cached Reynolds operator."""

    def __init__(
        self,
        atoms: Atoms,
        point_group: str,
        *,
        tol: float = DEFAULT_SYMMETRY_TOL,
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
        self._rep: PointGroupRepresentation | None = None
        if end <= start:
            self._zs: list[int] = []
            return
        core = atoms[start:end]
        self._zs = _atomic_numbers_from_atoms(core)
        built = build_point_group_representation(
            self._zs,
            core.get_positions(),
            self.point_group,
            tol=self.tol,
        )
        if built is None:
            raise SCGOValidationError(
                f"Cannot attach PointGroupProjection: geometry does not support "
                f"{self.point_group!r}."
            )
        self._rep, sym_pos = built
        pos = atoms.get_positions()
        pos[start:end] = sym_pos
        atoms.set_positions(pos, apply_constraint=False)

    def get_removed_dof(self, atoms: Atoms) -> int:
        _ = atoms
        if self._rep is None:
            return 0
        return self._rep.removed_dof

    def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
        start, end = self.core_start, self.core_end
        if end <= start or self._rep is None:
            return
        proposed = np.asarray(new[start:end], dtype=np.float64)
        if not np.all(np.isfinite(proposed)):
            new[start:end] = atoms.positions[start:end]
            return
        projected = self._rep.project_positions(proposed)
        asym_dev = float(np.max(np.linalg.norm(proposed - projected, axis=1)))
        if asym_dev > MAX_ASYMMETRIC_STEP_A or _has_collapsed_orbit(projected):
            new[start:end] = atoms.positions[start:end]
            return
        new[start:end] = projected

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        start, end = self.core_start, self.core_end
        if end <= start or self._rep is None:
            return
        core_pos = np.asarray(atoms.positions[start:end], dtype=np.float64)
        core_f = np.asarray(forces[start:end], dtype=np.float64)
        if not np.all(np.isfinite(core_pos)) or not np.all(np.isfinite(core_f)):
            # Preserve non-finite forces so optimizers never report false
            # convergence at fmax == 0.0 when the calculator diverges.
            logger.warning(
                "PointGroupProjection(%s) encountered non-finite core positions "
                "or forces; leaving forces unprojected.",
                self.point_group,
            )
            return
        pos_proj = self._rep.project_positions(core_pos)
        off_manifold = float(np.max(np.linalg.norm(core_pos - pos_proj, axis=1)))
        if off_manifold > orbit_off_manifold_threshold(self.tol):
            logger.warning(
                "PointGroupProjection(%s) detected off-manifold core geometry "
                "(max_dev=%.3f A); leaving core forces unprojected.",
                self.point_group,
                off_manifold,
            )
            return
        forces[start:end] = self._rep.project_forces(core_f)

    def index_shuffle(self, atoms: Atoms, _ind: Any) -> None:
        _ = atoms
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
    tol: float = DEFAULT_SYMMETRY_TOL,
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
