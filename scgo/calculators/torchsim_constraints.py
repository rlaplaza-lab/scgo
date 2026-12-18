"""TorchSim-side constraint implementations not provided by upstream torch-sim.

torch-sim ships ``FixAtoms``, ``FixCom`` and ``FixSymmetry`` but neither a
bond-length constraint nor a molecular point-group projector. This module
provides:

- :class:`TorchSimFixBondLengths`: convergent iterative SHAKE/RATTLE bond-length
  constraint honoring ASE ``FixBondLengths`` and :class:`torch_sim.constraints.FixAtoms`
  (fixed endpoints treated as infinitely massive).
- :class:`TorchSimPointGroupProjection`: exact bare-gas point-group position and
  force projector backed by ``libmolsymm``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixBondLengths as ASEFixBondLengths
from torch_sim.constraints import (
    Constraint,
    SystemConstraint,
    _cumsum_with_zero,
    _mask_constraint_indices,
)
from torch_sim.transforms import complete_cell

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.constraints import (
    MAX_ASYMMETRIC_STEP_A,
    MIN_ORBIT_SEPARATION_A,
    ORBIT_OFF_DIAG_MIN_A,
)
from scgo.system_types.composition import AdsorbateDefinition

__all__ = [
    "TorchSimFixBondLengths",
    "TorchSimPointGroupProjection",
    "build_torchsim_fixbondlengths_from_ase_batch",
    "build_torchsim_point_group_from_ase_batch",
    "collect_ase_fixbondlengths",
]


def _as_tensor(
    value: torch.Tensor | Sequence | np.ndarray,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Convert lists/arrays/tensors to ``dtype`` without forcing a host numpy copy.

    ``np.asarray(cuda_tensor)`` calls ``Tensor.numpy()`` and raises on CUDA. torch-sim
    moves constraints via ``Constraint.to(device)`` during ``initialize_state``, so
    constructors must accept already-on-device tensors.
    """
    if isinstance(value, torch.Tensor):
        out = value.detach()
        if dtype is not None:
            out = out.to(dtype=dtype)
    else:
        out = torch.as_tensor(value, dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


class TorchSimFixBondLengths(SystemConstraint):
    """TorchSim constraint that keeps selected interatomic distances fixed.

    Unlike :class:`torch_sim.constraints.FixAtoms`, which pins fixed atoms to
    their current positions, this constraint restores each listed bond to its
    target length after every proposed position update using iterative SHAKE
    (Newton-PCG Lagrange multipliers) and projects forces via RATTLE. Any atoms
    listed in ``fixed_atom_indices`` are treated as infinitely massive
    (``inv_mass = 0``), so they receive zero displacement and zero constraint
    force while mobile endpoints absorb the full correction.
    """

    def __init__(
        self,
        pairs: torch.Tensor | list[list[int]],
        bond_lengths: torch.Tensor | list[float],
        system_idx: torch.Tensor | list[int] | None = None,
        *,
        fixed_atom_indices: torch.Tensor | Sequence[int] | None = None,
        tolerance: float = 1e-10,
        maxiter: int = 50,
        device: torch.device | None = None,
        _local_pairs: torch.Tensor | None = None,
        _fixed_local_idx: torch.Tensor | None = None,
        _fixed_system_idx: torch.Tensor | None = None,
        _permuted: bool = False,
    ) -> None:
        pairs_t = _as_tensor(pairs, dtype=torch.long, device=device)
        if pairs_t.ndim != 2 or pairs_t.shape[1] != 2:
            raise SCGOValidationError(
                "FixBondLengths pairs must have shape (n_bonds, 2), "
                f"got {tuple(pairs_t.shape)}"
            )
        target_device = device if device is not None else pairs_t.device
        self.pairs = pairs_t
        lengths_dtype = (
            bond_lengths.dtype
            if isinstance(bond_lengths, torch.Tensor)
            and bond_lengths.is_floating_point()
            else torch.float64
        )
        self.bond_lengths = _as_tensor(
            bond_lengths, dtype=lengths_dtype, device=target_device
        )
        if self.bond_lengths.shape[0] != self.pairs.shape[0]:
            raise SCGOValidationError(
                "FixBondLengths bond_lengths must have one entry per pair "
                f"({self.pairs.shape[0]}), got {self.bond_lengths.shape[0]}"
            )
        if system_idx is None:
            sys_t = torch.zeros(
                self.pairs.shape[0], dtype=torch.long, device=target_device
            )
        else:
            sys_t = _as_tensor(system_idx, dtype=torch.long, device=target_device)
        if sys_t.ndim != 1 or sys_t.shape[0] != self.pairs.shape[0]:
            raise SCGOValidationError(
                "FixBondLengths system_idx must have shape "
                f"({self.pairs.shape[0]},), got {tuple(sys_t.shape)}"
            )
        self._system_idx = sys_t
        if fixed_atom_indices is None:
            self.fixed_atom_indices = torch.empty(
                0, dtype=torch.long, device=target_device
            )
        else:
            self.fixed_atom_indices = _as_tensor(
                fixed_atom_indices, dtype=torch.long, device=target_device
            ).reshape(-1)
        if _local_pairs is not None:
            self._local_pairs: torch.Tensor | None = _as_tensor(
                _local_pairs, dtype=torch.long, device=target_device
            )
            self._fixed_local_idx: torch.Tensor | None = (
                _as_tensor(
                    _fixed_local_idx, dtype=torch.long, device=target_device
                ).reshape(-1)
                if _fixed_local_idx is not None
                else torch.empty(0, dtype=torch.long, device=target_device)
            )
            self._fixed_system_idx: torch.Tensor | None = (
                _as_tensor(
                    _fixed_system_idx, dtype=torch.long, device=target_device
                ).reshape(-1)
                if _fixed_system_idx is not None
                else torch.empty(0, dtype=torch.long, device=target_device)
            )
        elif self.pairs.shape[0] == 0 or bool((self._system_idx == 0).all()):
            self._local_pairs = self.pairs.clone()
            self._fixed_local_idx = self.fixed_atom_indices.clone()
            self._fixed_system_idx = torch.zeros_like(self.fixed_atom_indices)
        else:
            self._local_pairs = None
            self._fixed_local_idx = None
            self._fixed_system_idx = None
        self._permuted = bool(_permuted)
        self.tolerance = float(tolerance)
        self.maxiter = int(maxiter)
        self._is_diagonal: bool = False
        if not self._permuted:
            self._refresh_diagonal_flag()

    def _refresh_diagonal_flag(self) -> None:
        if self.pairs.numel() == 0:
            self._is_diagonal = True
            return
        flat = self.pairs.reshape(-1)
        if bool((flat < 0).any()):
            self._is_diagonal = False
            return
        self._is_diagonal = bool(int(torch.bincount(flat).max().item()) <= 1)

    def _capture_local_indices(self, state: Any) -> None:
        """Lazily populate per-system local indices before any SimState permutation."""
        if (
            self._local_pairs is not None
            or self._permuted
            or not hasattr(state, "n_atoms_per_system")
        ):
            return
        offsets = _cumsum_with_zero(
            state.n_atoms_per_system.to(device=self.pairs.device, dtype=torch.long)
        )
        self._local_pairs = self.pairs - offsets[self._system_idx].unsqueeze(1)
        if self.fixed_atom_indices.numel() > 0 and hasattr(state, "system_idx"):
            sys_idx_all = state.system_idx.to(
                device=self.pairs.device, dtype=torch.long
            )
            valid = (self.fixed_atom_indices >= 0) & (
                self.fixed_atom_indices < sys_idx_all.shape[0]
            )
            valid_fixed = self.fixed_atom_indices[valid]
            self._fixed_system_idx = sys_idx_all[valid_fixed]
            self._fixed_local_idx = valid_fixed - offsets[self._fixed_system_idx]
        else:
            self._fixed_local_idx = torch.empty(
                0, dtype=torch.long, device=self.pairs.device
            )
            self._fixed_system_idx = torch.empty(
                0, dtype=torch.long, device=self.pairs.device
            )

    @property
    def system_idx(self) -> torch.Tensor:
        """Per-bond system indices (remapped by TorchSim on permuted SimState slices)."""
        return self._system_idx

    @system_idx.setter
    def system_idx(self, value: torch.Tensor) -> None:
        new_sys = _as_tensor(
            value, dtype=torch.long, device=self._system_idx.device
        ).reshape(-1)
        if new_sys.shape[0] != self.pairs.shape[0]:
            raise SCGOValidationError(
                "FixBondLengths system_idx must have shape "
                f"({self.pairs.shape[0]},), got {tuple(new_sys.shape)}"
            )
        old_sys = self._system_idx
        if not torch.equal(new_sys, old_sys):
            if (
                self._fixed_system_idx is not None
                and self._fixed_local_idx is not None
                and self._fixed_system_idx.numel() > 0
                and old_sys.numel() > 0
            ):
                matches = self._fixed_system_idx.unsqueeze(1) == old_sys.unsqueeze(0)
                has_match = matches.any(dim=1)
                bond_for_fixed = matches.to(torch.int64).argmax(dim=1)
                self._fixed_system_idx = new_sys[bond_for_fixed[has_match]]
                self._fixed_local_idx = self._fixed_local_idx[has_match]
            self._permuted = True
        self._system_idx = new_sys

    def _ensure_resolved(self, state: Any) -> None:
        """Recompute global pair and fixed-atom indices after a permuted SimState slice."""
        if not self._permuted:
            self._capture_local_indices(state)
            return
        if self._local_pairs is None or not hasattr(state, "n_atoms_per_system"):
            return
        offsets = _cumsum_with_zero(
            state.n_atoms_per_system.to(device=self.pairs.device, dtype=torch.long)
        )
        self.pairs = self._local_pairs + offsets[self._system_idx].unsqueeze(1)
        if (
            self._fixed_local_idx is not None
            and self._fixed_system_idx is not None
            and self._fixed_local_idx.numel() > 0
        ):
            self.fixed_atom_indices = (
                self._fixed_local_idx + offsets[self._fixed_system_idx]
            )
        else:
            self.fixed_atom_indices = torch.empty(
                0, dtype=torch.long, device=self.pairs.device
            )
        self._permuted = False
        self._refresh_diagonal_flag()

    def get_removed_dof(self, state: Any) -> torch.Tensor:
        """One degree of freedom removed per constrained bond, per system."""
        counts = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
        if self.pairs.shape[0] == 0:
            return counts
        idx = self.system_idx.to(device=state.device)
        counts.index_add_(
            0,
            idx,
            torch.ones(idx.shape[0], dtype=counts.dtype, device=counts.device),
        )
        return counts

    def _inv_mass_weights(
        self, n_atoms: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Return ``(n_atoms, 1)`` inverse-mass weights (0 for fixed atoms, 1 for mobile)."""
        inv_mass = torch.ones((n_atoms, 1), dtype=dtype, device=device)
        if self.fixed_atom_indices.numel() > 0:
            fixed = self.fixed_atom_indices.to(device=device)
            valid_fixed = fixed[(fixed >= 0) & (fixed < n_atoms)]
            if valid_fixed.numel() > 0:
                inv_mass[valid_fixed] = 0.0
        return inv_mass

    def _bond_deltas(self, positions: torch.Tensor, state: Any) -> torch.Tensor:
        """MIC displacements from atom i to j for every constrained bond."""
        self._ensure_resolved(state)
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        dr = positions[j] - positions[i]
        if dr.shape[0] == 0:
            return dr
        raw_pbc = state.pbc
        if isinstance(raw_pbc, bool) and not raw_pbc:
            return dr
        pbc = torch.as_tensor(raw_pbc, dtype=torch.bool, device=dr.device)
        if not bool(pbc.any()):
            return dr
        row_cells = state.cell.mT.to(dtype=dr.dtype, device=dr.device)
        if pbc.ndim == 1:
            pbc = (
                pbc.expand(3).unsqueeze(0).expand(row_cells.shape[0], 3)
                if pbc.numel() == 1
                else pbc[:3].unsqueeze(0).expand(row_cells.shape[0], 3)
            )
        present = torch.linalg.vector_norm(row_cells, dim=-1) > 1e-8
        effective_pbc = pbc & present
        if not bool(effective_pbc.any()):
            return dr
        masked_rows = torch.where(
            effective_pbc.unsqueeze(-1), row_cells, torch.zeros_like(row_cells)
        )
        completed_cols = complete_cell(masked_rows, effective_pbc).mT
        cells_inv = torch.linalg.inv(completed_cols)

        sys_idx = self._system_idx.to(device=dr.device)
        b_cols = completed_cols[sys_idx]
        b_inv = cells_inv[sys_idx]
        b_pbc = effective_pbc[sys_idx]

        dr_frac = torch.bmm(b_inv, dr.unsqueeze(-1)).squeeze(-1)
        dr_frac = dr_frac - torch.where(
            b_pbc, torch.round(dr_frac), torch.zeros_like(dr_frac)
        )
        dr_base = torch.bmm(b_cols, dr_frac.unsqueeze(-1)).squeeze(-1)

        offsets = torch.tensor([-1.0, 0.0, 1.0], device=dr.device, dtype=dr.dtype)
        grid = torch.cartesian_prod(offsets, offsets, offsets)
        shifts_m = grid.unsqueeze(0) * b_pbc.unsqueeze(1).to(dr.dtype)
        cart_shifts = torch.bmm(shifts_m, b_cols.mT)
        candidates = dr_base.unsqueeze(1) + cart_shifts
        best_idx = (candidates * candidates).sum(dim=-1).argmin(dim=1)
        return candidates[torch.arange(dr.shape[0], device=dr.device), best_idx]

    def _bond_directions(
        self, positions: torch.Tensor, state: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(distance, valid, unit MIC direction)`` for every bond."""
        deltas = self._bond_deltas(positions, state)
        dist = torch.linalg.norm(deltas, dim=1)
        valid = dist > 1e-12
        direction = torch.zeros_like(deltas)
        if bool(valid.any()):
            direction[valid] = deltas[valid] / dist[valid].unsqueeze(1)
        return dist, valid, direction

    def _apply_gram(
        self,
        vec: torch.Tensor,
        direction: torch.Tensor,
        inv_mass: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``(J W J^T) @ vec`` without materializing the Gram matrix."""
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        weighted_dir = vec.unsqueeze(1) * direction
        atom_buf = torch.zeros(
            (inv_mass.shape[0], 3),
            dtype=direction.dtype,
            device=direction.device,
        )
        atom_buf.index_add_(0, j, weighted_dir)
        atom_buf.index_add_(0, i, -weighted_dir)
        atom_buf.mul_(inv_mass)
        return ((atom_buf[j] - atom_buf[i]) * direction).sum(dim=1)

    def _solve_lagrange_multipliers(
        self,
        rhs: torch.Tensor,
        direction: torch.Tensor,
        inv_mass: torch.Tensor,
        active: torch.Tensor,
        *,
        tol: float,
        maxiter: int,
    ) -> torch.Tensor:
        """Solve ``(J W J^T) lambda = rhs`` with Jacobi-preconditioned CG."""
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        diag = inv_mass[i, 0] + inv_mass[j, 0]
        inv_diag = torch.where(
            active, 1.0 / diag.clamp_min(1e-30), torch.zeros_like(diag)
        )
        lam = torch.zeros_like(rhs)
        r = torch.where(active, rhs, torch.zeros_like(rhs))
        if self._is_diagonal:
            return inv_diag * r
        if float(r.abs().max().item()) <= tol:
            return lam
        z = inv_diag * r
        p = z.clone()
        rz_old = float(torch.dot(r, z).item())
        if rz_old <= 1e-30:
            return lam
        for step_idx in range(maxiter):
            ap = self._apply_gram(p, direction, inv_mass)
            p_ap = float(torch.dot(p, ap).item())
            if p_ap <= 1e-30:
                break
            alpha = rz_old / p_ap
            lam.add_(p, alpha=alpha)
            r.sub_(ap, alpha=alpha)
            if (step_idx % 4 == 3 or step_idx == maxiter - 1) and float(
                r.abs().max().item()
            ) <= tol:
                break
            z = inv_diag * r
            rz_new = float(torch.dot(r, z).item())
            if rz_new <= 1e-30:
                break
            p.mul_(rz_new / rz_old).add_(z)
            rz_old = rz_new
        return lam

    def adjust_positions(self, state: Any, new_positions: torch.Tensor) -> None:
        """Restore constrained bond lengths via iterative SHAKE (Newton-PCG)."""
        if self.pairs.shape[0] == 0:
            return
        self._ensure_resolved(state)
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        targets = self.bond_lengths.to(
            dtype=new_positions.dtype, device=new_positions.device
        )
        inv_mass = self._inv_mass_weights(
            new_positions.shape[0],
            dtype=new_positions.dtype,
            device=new_positions.device,
        )
        eps = float(torch.finfo(new_positions.dtype).eps)
        eff_tol = max(self.tolerance, eps * 16.0)
        cg_maxiter = max(self.maxiter, 50)
        for _ in range(self.maxiter):
            dist, valid, direction = self._bond_directions(new_positions, state)
            movable = (inv_mass[i, 0] + inv_mass[j, 0]) > 0.0
            active = valid & movable
            if not bool(active.any()):
                break
            err = torch.where(active, dist - targets, torch.zeros_like(dist))
            if float(err.abs().max().item()) <= eff_tol:
                break
            active_dir = torch.where(
                active.unsqueeze(1), direction, torch.zeros_like(direction)
            )
            lam = self._solve_lagrange_multipliers(
                err,
                active_dir,
                inv_mass,
                active,
                tol=eff_tol * 0.1,
                maxiter=cg_maxiter,
            )
            step = lam.unsqueeze(1) * active_dir
            disp = torch.zeros_like(new_positions)
            disp.index_add_(0, i, step)
            disp.index_add_(0, j, -step)
            disp.mul_(inv_mass)
            new_positions.add_(disp)

    def adjust_forces(self, state: Any, forces: torch.Tensor) -> None:
        """Project out bond-stretching force components via RATTLE (PCG)."""
        if self.pairs.shape[0] == 0:
            return
        self._ensure_resolved(state)
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inv_mass = self._inv_mass_weights(
            forces.shape[0],
            dtype=forces.dtype,
            device=forces.device,
        )
        _dist, valid, direction = self._bond_directions(state.positions, state)
        movable = (inv_mass[i, 0] + inv_mass[j, 0]) > 0.0
        active = valid & movable
        if not bool(active.any()):
            return
        active_dir = torch.where(
            active.unsqueeze(1), direction, torch.zeros_like(direction)
        )
        rel = forces[j] * inv_mass[j] - forces[i] * inv_mass[i]
        rhs = (rel * active_dir).sum(dim=1)
        eps = float(torch.finfo(forces.dtype).eps)
        eff_tol = max(self.tolerance, eps * 16.0)
        lam = self._solve_lagrange_multipliers(
            rhs,
            active_dir,
            inv_mass,
            active,
            tol=eff_tol,
            maxiter=max(self.maxiter, 50),
        )
        corr = lam.unsqueeze(1) * active_dir
        delta_f = torch.zeros_like(forces)
        delta_f.index_add_(0, i, corr)
        delta_f.index_add_(0, j, -corr)
        delta_f.mul_(inv_mass)
        forces.add_(delta_f)

    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Keep surviving bonds and pack pair/system indices into the filtered state."""
        if self.pairs.shape[0] == 0:
            return None
        if atom_mask.device != self.pairs.device:
            atom_mask = atom_mask.to(self.pairs.device)
        if system_mask.device != self._system_idx.device:
            system_mask = system_mask.to(self._system_idx.device)
        if self._permuted and self._local_pairs is not None:
            keep = system_mask[self._system_idx]
            if not keep.any():
                return None
            packed_systems = _mask_constraint_indices(
                self._system_idx[keep], system_mask
            )
            kept_local_pairs = self._local_pairs[keep]
            if (
                self._fixed_local_idx is not None
                and self._fixed_system_idx is not None
                and self._fixed_local_idx.numel() > 0
            ):
                fixed_keep = system_mask[self._fixed_system_idx]
                kept_fixed_local = self._fixed_local_idx[fixed_keep]
                packed_fixed_sys = _mask_constraint_indices(
                    self._fixed_system_idx[fixed_keep], system_mask
                )
            else:
                kept_fixed_local = torch.empty(
                    0, dtype=torch.long, device=self.pairs.device
                )
                packed_fixed_sys = torch.empty(
                    0, dtype=torch.long, device=self.pairs.device
                )
            return type(self)(
                kept_local_pairs,
                self.bond_lengths[keep],
                packed_systems,
                fixed_atom_indices=kept_fixed_local,
                tolerance=self.tolerance,
                maxiter=self.maxiter,
                device=self.pairs.device,
                _local_pairs=kept_local_pairs,
                _fixed_local_idx=kept_fixed_local,
                _fixed_system_idx=packed_fixed_sys,
                _permuted=True,
            )

        keep = atom_mask[self.pairs].all(dim=1) & system_mask[self._system_idx]
        if not keep.any():
            return None
        packed_pairs = _mask_constraint_indices(
            self.pairs[keep].reshape(-1), atom_mask
        ).reshape(-1, 2)
        packed_systems = _mask_constraint_indices(self._system_idx[keep], system_mask)
        packed_fixed = (
            _mask_constraint_indices(self.fixed_atom_indices, atom_mask)
            if self.fixed_atom_indices.numel() > 0
            else self.fixed_atom_indices
        )
        kept_local_pairs_opt: torch.Tensor | None = None
        kept_fixed_local_opt: torch.Tensor | None = None
        packed_fixed_sys_opt: torch.Tensor | None = None
        if self._local_pairs is not None:
            kept_local_pairs_opt = self._local_pairs[keep]
            if (
                self._fixed_local_idx is not None
                and self._fixed_system_idx is not None
                and self._fixed_local_idx.numel() > 0
            ):
                fixed_keep = (
                    system_mask[self._fixed_system_idx]
                    & atom_mask[self.fixed_atom_indices]
                )
                kept_fixed_local_opt = self._fixed_local_idx[fixed_keep]
                packed_fixed_sys_opt = _mask_constraint_indices(
                    self._fixed_system_idx[fixed_keep], system_mask
                )
            else:
                kept_fixed_local_opt = torch.empty(
                    0, dtype=torch.long, device=self.pairs.device
                )
                packed_fixed_sys_opt = torch.empty(
                    0, dtype=torch.long, device=self.pairs.device
                )
        return type(self)(
            packed_pairs,
            self.bond_lengths[keep],
            packed_systems,
            fixed_atom_indices=packed_fixed,
            tolerance=self.tolerance,
            maxiter=self.maxiter,
            device=self.pairs.device,
            _local_pairs=kept_local_pairs_opt,
            _fixed_local_idx=kept_fixed_local_opt,
            _fixed_system_idx=packed_fixed_sys_opt,
            _permuted=False,
        )

    def select_sub_constraint(
        self, atom_idx: torch.Tensor, sys_idx: int
    ) -> Self | None:
        """Keep bonds for ``sys_idx`` and renumber atoms to local indices."""
        if self.pairs.shape[0] == 0:
            return None
        if atom_idx.device != self.pairs.device:
            atom_idx = atom_idx.to(self.pairs.device)
        sys_mask = self._system_idx == sys_idx
        if not bool(sys_mask.any()):
            return None
        if self._local_pairs is not None:
            local_pairs = self._local_pairs[sys_mask]
            n_sub_atoms = int(atom_idx.numel())
            valid = ((local_pairs >= 0) & (local_pairs < n_sub_atoms)).all(dim=1)
            local_pairs = local_pairs[valid]
            if local_pairs.shape[0] == 0:
                return None
            if (
                self._fixed_local_idx is not None
                and self._fixed_system_idx is not None
                and self._fixed_local_idx.numel() > 0
            ):
                cand_fixed = self._fixed_local_idx[self._fixed_system_idx == sys_idx]
                local_fixed = cand_fixed[(cand_fixed >= 0) & (cand_fixed < n_sub_atoms)]
            else:
                local_fixed = torch.empty(0, dtype=torch.long, device=self.pairs.device)
            return type(self)(
                local_pairs,
                self.bond_lengths[sys_mask][valid],
                torch.zeros(
                    local_pairs.shape[0], dtype=torch.long, device=self.pairs.device
                ),
                fixed_atom_indices=local_fixed,
                tolerance=self.tolerance,
                maxiter=self.maxiter,
                device=self.pairs.device,
            )

        pairs = self.pairs[sys_mask]
        present = torch.isin(pairs, atom_idx).all(dim=1)
        pairs = pairs[present]
        if pairs.shape[0] == 0:
            return None
        local_index = {int(a): k for k, a in enumerate(atom_idx.tolist())}
        local_pairs = torch.tensor(
            [[local_index[int(a)], local_index[int(b)]] for a, b in pairs.tolist()],
            dtype=torch.long,
            device=self.pairs.device,
        )
        if self.fixed_atom_indices.numel() > 0:
            fixed_present = torch.isin(self.fixed_atom_indices, atom_idx)
            local_fixed = torch.tensor(
                [
                    local_index[int(a)]
                    for a in self.fixed_atom_indices[fixed_present].tolist()
                ],
                dtype=torch.long,
                device=self.pairs.device,
            )
        else:
            local_fixed = torch.empty(0, dtype=torch.long, device=self.pairs.device)
        return type(self)(
            local_pairs,
            self.bond_lengths[sys_mask][present],
            torch.zeros(pairs.shape[0], dtype=torch.long, device=self.pairs.device),
            fixed_atom_indices=local_fixed,
            tolerance=self.tolerance,
            maxiter=self.maxiter,
            device=self.pairs.device,
        )

    def reindex(self, atom_offset: int, system_offset: int) -> TorchSimFixBondLengths:
        """Return a copy with global atom/system indices shifted."""
        return type(self)(
            self.pairs + atom_offset,
            self.bond_lengths,
            self._system_idx + system_offset,
            fixed_atom_indices=self.fixed_atom_indices + atom_offset,
            tolerance=self.tolerance,
            maxiter=self.maxiter,
            device=self.pairs.device,
            _local_pairs=self._local_pairs,
            _fixed_local_idx=self._fixed_local_idx,
            _fixed_system_idx=(
                self._fixed_system_idx + system_offset
                if self._fixed_system_idx is not None
                else None
            ),
            _permuted=self._permuted,
        )

    @classmethod
    def merge(cls, constraints: list[Constraint]) -> TorchSimFixBondLengths:
        """Merge already-reindexed bond constraints into one."""
        bond_constraints = [c for c in constraints if isinstance(c, cls)]
        if not bond_constraints:
            raise SCGOValidationError(
                f"{cls.__name__}.merge requires at least one {cls.__name__}."
            )
        first = bond_constraints[0]
        device = first.pairs.device
        pairs = torch.cat([c.pairs for c in bond_constraints])
        lengths = torch.cat([c.bond_lengths for c in bond_constraints])
        systems = torch.cat([c._system_idx for c in bond_constraints])
        fixed = torch.cat([c.fixed_atom_indices for c in bond_constraints])
        has_local = all(c._local_pairs is not None for c in bond_constraints)
        local_pairs = (
            torch.cat(
                [c._local_pairs for c in bond_constraints if c._local_pairs is not None]
            )
            if has_local
            else None
        )
        fixed_local = (
            torch.cat(
                [
                    c._fixed_local_idx
                    for c in bond_constraints
                    if c._fixed_local_idx is not None
                ]
            )
            if has_local
            else None
        )
        fixed_sys = (
            torch.cat(
                [
                    c._fixed_system_idx
                    for c in bond_constraints
                    if c._fixed_system_idx is not None
                ]
            )
            if has_local
            else None
        )
        return cls(
            pairs,
            lengths,
            systems,
            fixed_atom_indices=fixed,
            tolerance=first.tolerance,
            maxiter=first.maxiter,
            device=device,
            _local_pairs=local_pairs,
            _fixed_local_idx=fixed_local,
            _fixed_system_idx=fixed_sys,
            _permuted=any(c._permuted for c in bond_constraints),
        )

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> TorchSimFixBondLengths:
        """Return a copy with all internal tensors moved to *device*/*dtype*."""
        return type(self)(
            self.pairs.to(device=device),
            self.bond_lengths.to(device=device, dtype=dtype),
            self._system_idx.to(device=device),
            fixed_atom_indices=self.fixed_atom_indices.to(device=device),
            tolerance=self.tolerance,
            maxiter=self.maxiter,
            device=device,
            _local_pairs=(
                self._local_pairs.to(device=device)
                if self._local_pairs is not None
                else None
            ),
            _fixed_local_idx=(
                self._fixed_local_idx.to(device=device)
                if self._fixed_local_idx is not None
                else None
            ),
            _fixed_system_idx=(
                self._fixed_system_idx.to(device=device)
                if self._fixed_system_idx is not None
                else None
            ),
            _permuted=self._permuted,
        )


class _GpuGroupRepEntry:
    """Cached device tensors for one system's linear Reynolds projector."""

    __slots__ = ("center", "n_atoms", "ops", "perms", "removed_dof")

    def __init__(
        self,
        ops: torch.Tensor,
        perms: torch.Tensor,
        center: torch.Tensor,
        n_atoms: int,
        removed_dof: int,
    ) -> None:
        self.ops = ops
        self.perms = perms
        self.center = center
        self.n_atoms = n_atoms
        self.removed_dof = removed_dof

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> _GpuGroupRepEntry:
        return _GpuGroupRepEntry(
            ops=self.ops.to(device=device, dtype=dtype),
            perms=self.perms.to(device=device),
            center=self.center.to(device=device, dtype=dtype),
            n_atoms=self.n_atoms,
            removed_dof=self.removed_dof,
        )


class TorchSimPointGroupProjection(SystemConstraint):
    """Project each system onto a molecular point group natively on GPU.

    Caches the finite/compact orthogonal representation ``{(R_g, pi_g)}`` once per
    system and executes batched Reynolds averaging via index-gather + ``torch.einsum``
    with zero per-step ``molsymm`` calls or CPU round-trips.
    """

    def __init__(
        self,
        atomic_numbers: Sequence[Sequence[int]],
        point_group: str,
        *,
        tol: float = DEFAULT_SYMMETRY_TOL,
        system_offsets: Sequence[int] | None = None,
        system_idx: torch.Tensor | Sequence[int] | None = None,
        local_offsets: Sequence[int] | None = None,
        device: torch.device | None = None,
        _representations: Sequence[_GpuGroupRepEntry | None] | None = None,
        _offsets_stale: bool = False,
    ) -> None:
        from scgo.symmetry.policy import normalize_point_group

        pg = normalize_point_group(point_group)
        if pg is None:
            raise SCGOValidationError(
                "TorchSimPointGroupProjection requires a point group."
            )
        self.point_group = pg
        self.tol = float(tol)
        self.atomic_numbers = [list(zs) for zs in atomic_numbers]
        if system_offsets is None:
            if self.atomic_numbers:
                offsets = [0]
                for zs in self.atomic_numbers[:-1]:
                    offsets.append(offsets[-1] + len(zs))
                self.system_offsets = offsets
            else:
                self.system_offsets = []
        else:
            self.system_offsets = [int(o) for o in system_offsets]
        if system_idx is None:
            sys_t = torch.arange(
                len(self.atomic_numbers), dtype=torch.long, device=device
            )
        else:
            sys_t = _as_tensor(system_idx, dtype=torch.long, device=device).reshape(-1)
        if len(self.system_offsets) != len(self.atomic_numbers):
            raise SCGOValidationError(
                "TorchSimPointGroupProjection system_offsets length must match "
                "atomic_numbers."
            )
        if int(sys_t.numel()) != len(self.atomic_numbers):
            raise SCGOValidationError(
                "TorchSimPointGroupProjection system_idx length must match "
                "atomic_numbers."
            )
        self._system_idx = sys_t
        self._offsets_stale = bool(_offsets_stale)
        if local_offsets is not None:
            self._local_offsets = [int(o) for o in local_offsets]
        elif len(self.atomic_numbers) == 1 and int(self._system_idx[0].item()) == 0:
            self._local_offsets = [self.system_offsets[0]]
        else:
            self._local_offsets = [0] * len(self.atomic_numbers)
        self._device = device
        if _representations is not None and len(_representations) == len(
            self.atomic_numbers
        ):
            self._reps: list[_GpuGroupRepEntry | None] = list(_representations)
        else:
            self._reps = [None] * len(self.atomic_numbers)

    @property
    def system_idx(self) -> torch.Tensor:
        """Per-entry system indices (remapped by TorchSim on permuted SimState slices)."""
        return self._system_idx

    @system_idx.setter
    def system_idx(self, value: torch.Tensor) -> None:
        new_sys = _as_tensor(
            value, dtype=torch.long, device=self._system_idx.device
        ).reshape(-1)
        if int(new_sys.numel()) != len(self.atomic_numbers):
            raise SCGOValidationError(
                "TorchSimPointGroupProjection system_idx length must match "
                "atomic_numbers."
            )
        if not torch.equal(new_sys, self._system_idx):
            self._offsets_stale = True
        self._system_idx = new_sys

    def _entry_start(self, entry_idx: int, sys_atom_starts: list[int] | None) -> int:
        if sys_atom_starts is not None:
            sys_i = int(self.system_idx[entry_idx].item())
            return sys_atom_starts[sys_i] + self._local_offsets[entry_idx]
        return self.system_offsets[entry_idx]

    @staticmethod
    def _system_atom_starts(state: Any) -> list[int] | None:
        n_per_sys = getattr(state, "n_atoms_per_system", None)
        if not isinstance(n_per_sys, torch.Tensor):
            return None
        return [int(v) for v in _cumsum_with_zero(n_per_sys).detach().cpu().tolist()]

    def _ensure_entry_rep(
        self,
        entry_idx: int,
        ref_positions: torch.Tensor,
        start: int,
        end: int,
    ) -> _GpuGroupRepEntry | None:
        rep = self._reps[entry_idx]
        target_dev = ref_positions.device
        target_dt = ref_positions.dtype
        if rep is not None:
            if rep.ops.device != target_dev or rep.ops.dtype != target_dt:
                rep = rep.to(device=target_dev, dtype=target_dt)
                self._reps[entry_idx] = rep
            return rep
        zs = self.atomic_numbers[entry_idx]
        if not zs:
            return None
        from scgo.symmetry.constraints import build_point_group_representation

        pos_np = (
            ref_positions[start:end]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        built = build_point_group_representation(
            zs, pos_np, self.point_group, tol=self.tol
        )
        if built is None:
            return None
        cpu_rep, _ = built
        gpu_rep = _GpuGroupRepEntry(
            ops=torch.as_tensor(cpu_rep.ops, dtype=target_dt, device=target_dev),
            perms=torch.as_tensor(cpu_rep.perms, dtype=torch.long, device=target_dev),
            center=torch.as_tensor(cpu_rep.center, dtype=target_dt, device=target_dev),
            n_atoms=cpu_rep.n_atoms,
            removed_dof=cpu_rep.removed_dof,
        )
        self._reps[entry_idx] = gpu_rep
        return gpu_rep

    def get_removed_dof(self, state: Any) -> torch.Tensor:
        removed = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
        if not self.atomic_numbers:
            return removed
        sys_starts = self._system_atom_starts(state)
        ref_pos = getattr(state, "positions", None)
        sys_ids = [int(s) for s in self.system_idx.detach().cpu().tolist()]
        for entry_idx, zs in enumerate(self.atomic_numbers):
            if not zs:
                continue
            sys_id = sys_ids[entry_idx]
            if sys_id < 0 or sys_id >= state.n_systems:
                continue
            rep = self._reps[entry_idx]
            if rep is None and isinstance(ref_pos, torch.Tensor):
                start = self._entry_start(entry_idx, sys_starts)
                rep = self._ensure_entry_rep(entry_idx, ref_pos, start, start + len(zs))
            if rep is not None:
                removed[sys_id] += int(rep.removed_dof)
        return removed

    def adjust_positions(self, state: Any, new_positions: torch.Tensor) -> None:
        if not self.atomic_numbers:
            return
        sys_starts = self._system_atom_starts(state)
        buckets: dict[tuple[int, int], list[tuple[int, int, _GpuGroupRepEntry]]] = {}
        for entry_idx, zs in enumerate(self.atomic_numbers):
            if not zs:
                continue
            start = self._entry_start(entry_idx, sys_starts)
            end = start + len(zs)
            rep = self._ensure_entry_rep(entry_idx, state.positions, start, end)
            if rep is None:
                rep = self._ensure_entry_rep(entry_idx, new_positions, start, end)
            if rep is None:
                new_positions[start:end] = state.positions[start:end]
                continue
            key = (int(rep.ops.shape[0]), rep.n_atoms)
            buckets.setdefault(key, []).append((start, end, rep))

        for (_g_order, n_atoms), items in buckets.items():
            idx_slices = torch.cat(
                [
                    torch.arange(s, e, dtype=torch.long, device=new_positions.device)
                    for s, e, _ in items
                ]
            )
            pos_b = new_positions[idx_slices].view(len(items), n_atoms, 3)  # (B, N, 3)
            centers = torch.stack([it[2].center for it in items], dim=0)  # (B, 3)
            ops_b = torch.stack([it[2].ops for it in items], dim=0)  # (B, G, 3, 3)
            perms_b = torch.stack([it[2].perms for it in items], dim=0)  # (B, G, N)

            rel = pos_b - centers[:, None, :]  # (B, N, 3)
            b_idx = torch.arange(len(items), device=new_positions.device)[:, None, None]
            gathered = rel[b_idx, perms_b]  # (B, G, N, 3)
            proj = centers[:, None, :] + torch.einsum(
                "bgni,bgji->bgnj", gathered, ops_b
            ).mean(dim=1)

            finite_ok = torch.isfinite(pos_b).all(dim=(1, 2))
            max_asym = torch.linalg.norm(pos_b - proj, dim=-1).amax(dim=1)
            valid = finite_ok & (max_asym <= MAX_ASYMMETRIC_STEP_A)
            if n_atoms >= 2:
                pdiff = proj[:, :, None, :] - proj[:, None, :, :]
                dist_sq = (pdiff * pdiff).sum(dim=-1)
                eye_mask = torch.eye(
                    n_atoms, dtype=torch.bool, device=new_positions.device
                )[None, :, :]
                dist_sq = dist_sq.masked_fill(eye_mask, float("inf"))
                min_d2 = dist_sq.amin(dim=(1, 2))
                valid = valid & (min_d2 >= MIN_ORBIT_SEPARATION_A**2)

            prev_b = state.positions[idx_slices].view(len(items), n_atoms, 3)
            final_b = torch.where(valid[:, None, None], proj, prev_b)
            new_positions[idx_slices] = final_b.reshape(-1, 3)

    def adjust_forces(self, state: Any, forces: torch.Tensor) -> None:
        if not self.atomic_numbers:
            return
        sys_starts = self._system_atom_starts(state)
        buckets: dict[tuple[int, int], list[tuple[int, int, _GpuGroupRepEntry]]] = {}
        for entry_idx, zs in enumerate(self.atomic_numbers):
            if not zs:
                continue
            start = self._entry_start(entry_idx, sys_starts)
            end = start + len(zs)
            rep = self._ensure_entry_rep(entry_idx, state.positions, start, end)
            if rep is None:
                forces[start:end] = 0.0
                continue
            key = (int(rep.ops.shape[0]), rep.n_atoms)
            buckets.setdefault(key, []).append((start, end, rep))

        off_thresh = max(10.0 * self.tol, ORBIT_OFF_DIAG_MIN_A)
        for (_g_order, n_atoms), items in buckets.items():
            idx_slices = torch.cat(
                [
                    torch.arange(s, e, dtype=torch.long, device=forces.device)
                    for s, e, _ in items
                ]
            )
            pos_b = state.positions[idx_slices].view(len(items), n_atoms, 3)
            f_b = forces[idx_slices].view(len(items), n_atoms, 3)
            centers = torch.stack([it[2].center for it in items], dim=0)
            ops_b = torch.stack([it[2].ops for it in items], dim=0)
            perms_b = torch.stack([it[2].perms for it in items], dim=0)

            b_idx = torch.arange(len(items), device=forces.device)[:, None, None]
            rel_pos = pos_b - centers[:, None, :]
            pos_proj = centers[:, None, :] + torch.einsum(
                "bgni,bgji->bgnj", rel_pos[b_idx, perms_b], ops_b
            ).mean(dim=1)
            on_manifold = (
                torch.isfinite(pos_b).all(dim=(1, 2))
                & torch.isfinite(f_b).all(dim=(1, 2))
                & (
                    torch.linalg.norm(pos_b - pos_proj, dim=-1).amax(dim=1)
                    <= off_thresh
                )
            )

            f_proj = torch.einsum("bgni,bgji->bgnj", f_b[b_idx, perms_b], ops_b).mean(
                dim=1
            )
            zeros = torch.zeros_like(f_proj)
            forces[idx_slices] = torch.where(
                on_manifold[:, None, None], f_proj, zeros
            ).reshape(-1, 3)

    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Keep projections for surviving systems; pack offsets into the filtered state.

        TorchSim calls this when an in-flight batch drops converged systems. Returning
        ``None`` for a partial mask would leave remaining systems unconstrained.
        """
        mask = atom_mask.detach().to(dtype=torch.bool).cpu()
        sys_mask = system_mask.detach().to(dtype=torch.bool).cpu()
        dropped_atoms_before = torch.cumsum(~mask, dim=0)
        dropped_systems_before = torch.cumsum(~sys_mask, dim=0)
        kept_zs: list[list[int]] = []
        kept_offsets: list[int] = []
        kept_local_offsets: list[int] = []
        kept_sys_idx: list[int] = []
        kept_reps: list[_GpuGroupRepEntry | None] = []
        n_sys = int(sys_mask.numel())
        sys_ids_list = [int(s) for s in self.system_idx.detach().cpu().tolist()]
        for entry_idx, zs in enumerate(self.atomic_numbers):
            sys_id = sys_ids_list[entry_idx]
            if sys_id < 0 or sys_id >= n_sys or not bool(sys_mask[sys_id]):
                continue
            if len(zs) == 0:
                continue
            if not self._offsets_stale:
                start = self.system_offsets[entry_idx]
                end = start + len(zs)
                if end <= int(mask.numel()) and not bool(mask[start:end].all()):
                    continue
                new_start = (
                    int(start - int(dropped_atoms_before[start].item()))
                    if start < int(mask.numel())
                    else start
                )
            else:
                new_start = self._local_offsets[entry_idx]
            new_sys_id = int(sys_id - int(dropped_systems_before[sys_id].item()))
            kept_zs.append(list(zs))
            kept_offsets.append(new_start)
            kept_local_offsets.append(self._local_offsets[entry_idx])
            kept_sys_idx.append(new_sys_id)
            kept_reps.append(self._reps[entry_idx])
        if not kept_zs:
            return None
        return type(self)(
            kept_zs,
            self.point_group,
            tol=self.tol,
            system_offsets=kept_offsets,
            system_idx=kept_sys_idx,
            local_offsets=kept_local_offsets,
            device=self._device,
            _representations=kept_reps,
            _offsets_stale=self._offsets_stale,
        )

    def select_sub_constraint(
        self, atom_idx: torch.Tensor, sys_idx: int
    ) -> Self | None:
        sys_ids_list = [int(s) for s in self.system_idx.detach().cpu().tolist()]
        try:
            entry_idx = sys_ids_list.index(int(sys_idx))
        except ValueError:
            return None
        zs = self.atomic_numbers[entry_idx]
        if len(zs) == 0:
            return None
        n_sub_atoms = int(atom_idx.numel())
        if n_sub_atoms == 0:
            return None
        local_start = self._local_offsets[entry_idx]
        if local_start < 0 or local_start + len(zs) > n_sub_atoms:
            return None
        return type(self)(
            [zs],
            self.point_group,
            tol=self.tol,
            system_offsets=[local_start],
            system_idx=[0],
            local_offsets=[local_start],
            device=self._device,
            _representations=[self._reps[entry_idx]],
        )

    def reindex(
        self, atom_offset: int, system_offset: int
    ) -> TorchSimPointGroupProjection:
        return type(self)(
            self.atomic_numbers,
            self.point_group,
            tol=self.tol,
            system_offsets=[o + atom_offset for o in self.system_offsets],
            system_idx=self.system_idx + int(system_offset),
            local_offsets=self._local_offsets,
            device=self._device,
            _representations=self._reps,
        )

    @classmethod
    def merge(cls, constraints: list[Constraint]) -> TorchSimPointGroupProjection:
        pg_constraints = [c for c in constraints if isinstance(c, cls)]
        if not pg_constraints:
            raise SCGOValidationError(
                f"{cls.__name__}.merge requires at least one {cls.__name__}."
            )
        first = pg_constraints[0]
        zs_all: list[list[int]] = []
        offsets: list[int] = []
        local_offsets: list[int] = []
        sys_ids: list[torch.Tensor] = []
        reps_all: list[_GpuGroupRepEntry | None] = []
        for c in pg_constraints:
            if c.point_group != first.point_group or c.tol != first.tol:
                raise SCGOValidationError(
                    f"{cls.__name__}.merge requires matching point_group and tol "
                    f"across merged constraints; got ({first.point_group!r}, "
                    f"tol={first.tol}) vs ({c.point_group!r}, tol={c.tol})."
                )
            zs_all.extend(c.atomic_numbers)
            offsets.extend(c.system_offsets)
            local_offsets.extend(c._local_offsets)
            sys_ids.append(c.system_idx.to(device=first.system_idx.device))
            reps_all.extend(c._reps)
        return cls(
            zs_all,
            first.point_group,
            tol=first.tol,
            system_offsets=offsets,
            system_idx=torch.cat(sys_ids),
            local_offsets=local_offsets,
            device=first._device,
            _representations=reps_all,
        )

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> TorchSimPointGroupProjection:
        moved_reps = [
            rep.to(device=device, dtype=dtype) if rep is not None else None
            for rep in self._reps
        ]
        return type(self)(
            self.atomic_numbers,
            self.point_group,
            tol=self.tol,
            system_offsets=self.system_offsets,
            system_idx=self.system_idx.to(device=device),
            local_offsets=self._local_offsets,
            device=device,
            _representations=moved_reps,
        )


def build_torchsim_point_group_from_ase_batch(
    atoms_list: Sequence[Atoms],
    point_group: str | None,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> TorchSimPointGroupProjection | None:
    """Build a batch point-group projection from ASE structures (core slice)."""
    from scgo.symmetry.analyze import resolve_core_bounds
    from scgo.symmetry.constraints import build_point_group_representation
    from scgo.symmetry.policy import normalize_point_group

    pg = normalize_point_group(point_group)
    if pg is None or not atoms_list:
        return None
    target_dtype = torch.float64 if dtype is None else dtype
    zs_all: list[list[int]] = []
    offsets: list[int] = []
    local_offsets: list[int] = []
    reps_all: list[_GpuGroupRepEntry | None] = []
    batch_offset = 0
    for atoms in atoms_list:
        start, end = resolve_core_bounds(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        core_zs = [int(z) for z in atoms.get_atomic_numbers()[start:end]]
        zs_all.append(core_zs)
        offsets.append(batch_offset + start)
        local_offsets.append(start)
        batch_offset += len(atoms)
        if core_zs:
            built = build_point_group_representation(
                core_zs,
                atoms.get_positions()[start:end],
                pg,
                tol=tol,
            )
            if built is not None:
                cpu_rep, _ = built
                reps_all.append(
                    _GpuGroupRepEntry(
                        ops=torch.as_tensor(
                            cpu_rep.ops, dtype=target_dtype, device=device
                        ),
                        perms=torch.as_tensor(
                            cpu_rep.perms, dtype=torch.long, device=device
                        ),
                        center=torch.as_tensor(
                            cpu_rep.center, dtype=target_dtype, device=device
                        ),
                        n_atoms=cpu_rep.n_atoms,
                        removed_dof=cpu_rep.removed_dof,
                    )
                )
            else:
                reps_all.append(None)
        else:
            reps_all.append(None)
    return TorchSimPointGroupProjection(
        zs_all,
        pg,
        tol=tol,
        system_offsets=offsets,
        system_idx=list(range(len(zs_all))),
        local_offsets=local_offsets,
        device=device,
        _representations=reps_all,
    )


def collect_ase_fixbondlengths(
    atoms: Atoms, offset: int = 0
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract ASE ``FixBondLengths`` pairs/lengths with global atom indices.

    Args:
        atoms: ASE structure (single system).
        offset: Atom-index offset for batching into a global index space.

    Returns:
        A list of ``(pairs, lengths)`` tuples, one per non-empty
        ``FixBondLengths`` constraint found on ``atoms``. ``pairs`` is a
        ``(n_bonds, 2)`` long tensor of global atom indices (with negative local
        indices normalized modulo ``len(atoms)`` before adding ``offset``) and
        ``lengths`` is a ``(n_bonds,)`` float64 tensor of target bond lengths
        (taken from the constraint's cached ``bondlengths`` when present, else
        measured from the current geometry).
    """
    n_atoms = len(atoms)
    if n_atoms == 0:
        return []
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for constraint in atoms.constraints:
        if not isinstance(constraint, ASEFixBondLengths):
            continue
        raw_pairs = np.asarray(constraint.pairs, dtype=np.int64)
        if raw_pairs.size == 0:
            continue
        local_pairs = raw_pairs.reshape(-1, 2) % n_atoms
        if getattr(constraint, "bondlengths", None) is not None:
            lengths = np.asarray(constraint.bondlengths, dtype=np.float64).reshape(-1)
        else:
            lengths = np.array(
                [atoms.get_distance(int(a), int(b), mic=True) for a, b in local_pairs],
                dtype=np.float64,
            )
        global_pairs = local_pairs + offset
        out.append(
            (
                torch.as_tensor(global_pairs, dtype=torch.long),
                torch.as_tensor(lengths, dtype=torch.float64),
            )
        )
    return out


def build_torchsim_fixbondlengths_from_ase_batch(
    atoms_list: Sequence[Atoms],
    device: torch.device | str | int | None,
    *,
    fixed_atom_indices: torch.Tensor | Sequence[int] | None = None,
) -> TorchSimFixBondLengths | None:
    """Map per-structure ASE ``FixBondLengths`` to one global TorchSim constraint.

    Mirrors :func:`~scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch`: torch-sim does not
    read ``atoms.constraints`` so SCGO builds the TorchSim constraint explicitly
    and attaches it to the ``SimState`` before calling ``ts.optimize``.

    Args:
        atoms_list: One or more ASE systems in batch order.
        device: ``torch.device`` for the index/length tensors.
        fixed_atom_indices: Optional global indices of atoms pinned by
            ``FixAtoms``; these atoms are treated as infinitely massive so bond
            projections never move them or inject forces onto them.

    Returns:
        A :class:`TorchSimFixBondLengths` instance, or ``None`` if no
        ``FixBondLengths`` constraints are present.
    """
    target_dev = torch.device(device) if device is not None else None
    fixed_t = (
        _as_tensor(fixed_atom_indices, dtype=torch.long).reshape(-1)
        if fixed_atom_indices is not None
        else None
    )
    pairs_all: list[torch.Tensor] = []
    local_pairs_all: list[torch.Tensor] = []
    lengths_all: list[torch.Tensor] = []
    systems_all: list[torch.Tensor] = []
    fixed_local_all: list[torch.Tensor] = []
    fixed_sys_all: list[torch.Tensor] = []
    offset = 0
    for batch_idx, atoms in enumerate(atoms_list):
        n_sys_atoms = len(atoms)
        sys_bonds = collect_ase_fixbondlengths(atoms, offset=offset)
        if sys_bonds:
            for pairs, lengths in sys_bonds:
                pairs_all.append(pairs)
                local_pairs_all.append(pairs - offset)
                lengths_all.append(lengths)
                systems_all.append(
                    torch.full((pairs.shape[0],), batch_idx, dtype=torch.long)
                )
            if fixed_t is not None and fixed_t.numel() > 0:
                in_sys = (fixed_t >= offset) & (fixed_t < offset + n_sys_atoms)
                f_local = (fixed_t[in_sys] - offset).to(dtype=torch.long)
                if f_local.numel() > 0:
                    fixed_local_all.append(f_local)
                    fixed_sys_all.append(
                        torch.full(
                            (f_local.numel(),),
                            batch_idx,
                            dtype=torch.long,
                            device=f_local.device,
                        )
                    )
        offset += n_sys_atoms
    if not pairs_all:
        return None
    empty_long = torch.empty(0, dtype=torch.long)
    return TorchSimFixBondLengths(
        torch.cat(pairs_all),
        torch.cat(lengths_all),
        torch.cat(systems_all),
        fixed_atom_indices=fixed_atom_indices,
        device=target_dev,
        _local_pairs=torch.cat(local_pairs_all),
        _fixed_local_idx=(
            torch.cat(fixed_local_all) if fixed_local_all else empty_long
        ),
        _fixed_system_idx=(torch.cat(fixed_sys_all) if fixed_sys_all else empty_long),
    )
