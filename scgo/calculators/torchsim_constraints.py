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

import itertools
import logging
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths

if TYPE_CHECKING:
    import torch
    from torch_sim.constraints import (
        Constraint,
        SystemConstraint,
        _cumsum_with_zero,
        _mask_constraint_indices,
    )
else:
    try:
        import torch
        from torch_sim.constraints import (
            Constraint,
            SystemConstraint,
            _cumsum_with_zero,
            _mask_constraint_indices,
        )
    except ImportError:  # pragma: no cover - core-only env without MLIP extras
        torch = None
        Constraint = object
        SystemConstraint = object
        _cumsum_with_zero = None
        _mask_constraint_indices = None

from scgo.calculators.torch_device import as_torch_device, normalize_pbc_tensor
from scgo.calculators.torchsim_autobatch import register_torchsim_warning_filters
from scgo.constants import DEFAULT_SYMMETRY_TOL, orbit_off_manifold_threshold
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.symmetry.constraints import (
    MAX_ASYMMETRIC_STEP_A,
    MIN_ORBIT_SEPARATION_A,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.utils.logging import get_logger
from scgo.utils.validation import extract_fixatoms_indices, normalize_atom_index

logger = get_logger(__name__)

_UNSET = object()

# Tolerance and iteration constants for cell completion, MIC, and SHAKE/RATTLE solvers.
# Intentionally looser than geometry_math.ZERO_VECTOR_TOL (1e-12) because TorchSim
# states may use float32 (eps ~ 1.19e-7), where near-zero lattice norms must still be
# treated as degenerate/missing rather than inverted.
_CELL_VECTOR_NORM_TOL: float = 1e-8
_BOND_LENGTH_MIN_TOL: float = 1e-12
_SOLVER_ZERO_TOL: float = 1e-30
_SOLVER_EPS_SCALE: float = 16.0
_DEFAULT_SHAKE_TOLERANCE: float = 1e-10
_DEFAULT_SHAKE_MAXITER: int = 50
_PCG_MIN_MAXITER: int = 50
_PCG_RESIDUAL_CHECK_CADENCE: int = 4
_SHAKE_PCG_TOL_FACTOR: float = 0.1


def _try_weakref(obj: Any) -> weakref.ReferenceType[Any] | None:
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


class _TensorVersionCache:
    """Single-slot cache keyed by metadata plus weakref identity checks on tensors."""

    __slots__ = ("_key", "_refs", "_val", "_has_val")

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._refs: tuple[weakref.ReferenceType[Any] | None, ...] = ()
        self._val: Any = None
        self._has_val: bool = False

    def clear(self) -> None:
        self._key = None
        self._refs = ()
        self._val = None
        self._has_val = False

    def get(self, key: tuple[Any, ...], objs: tuple[Any, ...]) -> tuple[bool, Any]:
        if not self._has_val or self._key != key or len(self._refs) != len(objs):
            return False, None
        for ref, obj in zip(self._refs, objs, strict=True):
            if obj is None:
                if ref is not None:
                    return False, None
            elif ref is None or ref() is not obj:
                return False, None
        return True, self._val

    def put(self, key: tuple[Any, ...], objs: tuple[Any, ...], val: Any) -> Any:
        self._key = key
        self._refs = tuple(_try_weakref(o) if o is not None else None for o in objs)
        self._val = val
        self._has_val = True
        return val

    def __deepcopy__(self, memo: dict[int, Any]) -> _TensorVersionCache:
        _ = memo
        return _TensorVersionCache()


def _empty_long(device: torch.device | None) -> torch.Tensor:
    return torch.empty(0, dtype=torch.long, device=device)


__all__ = [
    "TorchSimFixBondLengths",
    "TorchSimPointGroupProjection",
    "build_torchsim_fixatoms_from_ase_batch",
    "build_torchsim_fixbondlengths_from_ase_batch",
    "build_torchsim_point_group_from_ase_batch",
    "collect_ase_fixatoms_indices",
    "collect_ase_fixbondlengths",
]


def collect_ase_fixatoms_indices(atoms: Atoms) -> list[int]:
    """Return sorted unique indices fixed by ASE :class:`ase.constraints.FixAtoms`.

    Negative indices (ASE allows ``FixAtoms(indices=[-1])``) are normalized to
    their positive equivalents so that batching them into global TorchSim
    indices cannot freeze the wrong atom.

    Raises:
        SCGOValidationError: If an unsupported ASE constraint is attached (instead
            of silently dropping it during GPU relaxation).
    """
    from scgo.symmetry.constraints import PointGroupProjection

    unsupported = [
        type(c).__name__
        for c in atoms.constraints
        if not isinstance(c, (ASEFixAtoms, ASEFixBondLengths, PointGroupProjection))
    ]
    if unsupported:
        names = ", ".join(sorted(set(unsupported)))
        raise SCGOValidationError(
            f"Unsupported ASE constraint(s) for TorchSim batched execution: {names}. "
            "Only FixAtoms, FixBondLengths, and PointGroupProjection are supported."
        )

    n_atoms = len(atoms)
    if n_atoms == 0:
        if any(isinstance(c, ASEFixAtoms) for c in atoms.constraints):
            logger.warning("Ignoring FixAtoms on an empty Atoms object")
        return []

    return sorted(extract_fixatoms_indices(atoms))


def build_torchsim_fixatoms_from_ase_batch(
    atoms_list: Sequence[Atoms],
    device: torch.device | str | int | None,
) -> Any:
    """Map per-structure ASE ``FixAtoms`` to one TorchSim ``FixAtoms`` (global indices)."""
    from torch_sim.constraints import FixAtoms as TSFixAtoms  # type: ignore

    register_torchsim_warning_filters()

    merged: list[int] = []
    offset = 0
    for atoms in atoms_list:
        merged.extend(offset + idx for idx in collect_ase_fixatoms_indices(atoms))
        offset += len(atoms)
    if not merged:
        return None
    idx_t = torch.tensor(merged, device=device, dtype=torch.long)
    return TSFixAtoms(atom_idx=idx_t)


def _complete_cell(cell: torch.Tensor, pbc: torch.Tensor) -> torch.Tensor:
    """Complete zero rows of batched ``(B, 3, 3)`` row-vector cells."""
    target_device = cell.device
    cell_cpu = cell.detach().cpu()
    pbc_cpu = pbc.detach().cpu()
    batch_size = int(cell_cpu.shape[0])
    if (
        batch_size > 1
        and bool((cell_cpu[1:] == cell_cpu[0:1]).all())
        and bool((pbc_cpu[1:] == pbc_cpu[0:1]).all())
    ):
        return (
            _complete_cell(cell_cpu[0:1], pbc_cpu[0:1])
            .to(device=target_device)
            .expand(batch_size, 3, 3)
            .clone()
        )
    out_cpu = cell_cpu.clone()
    eye = torch.eye(3, dtype=out_cpu.dtype)
    for b in range(batch_size):
        c = out_cpu[b]
        missing = [
            k
            for k in range(3)
            if not bool(pbc_cpu[b, k])
            or float(torch.linalg.vector_norm(c[k]).item()) <= _CELL_VECTOR_NORM_TOL
        ]
        if len(missing) == 3:
            c.copy_(eye)
        elif len(missing) == 2:
            present_k = next(k for k in range(3) if k not in missing)
            u0 = c[present_k] / torch.linalg.vector_norm(c[present_k])
            basis = eye[int(torch.argmin(u0.abs()).item())]
            u1 = basis - torch.dot(basis, u0) * u0
            u1 = u1 / torch.linalg.vector_norm(u1)
            c[missing[0]] = u1
            c[missing[1]] = torch.linalg.cross(u0, u1)
            if float(torch.linalg.det(c).item()) < 0.0:
                c[missing[0]] = -c[missing[0]]
        elif len(missing) == 1:
            k = missing[0]
            v = torch.linalg.cross(c[(k - 2) % 3], c[(k - 1) % 3])
            v_norm = torch.linalg.vector_norm(v)
            if float(v_norm.item()) <= _CELL_VECTOR_NORM_TOL:
                raise SCGOValidationError(
                    "Cannot complete cell: present periodic lattice vectors are collinear."
                )
            c[k] = v / v_norm
    return out_cpu.to(device=target_device)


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
        tolerance: float = _DEFAULT_SHAKE_TOLERANCE,
        maxiter: int = _DEFAULT_SHAKE_MAXITER,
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
        if (
            self.bond_lengths.ndim != 1
            or self.bond_lengths.shape[0] != self.pairs.shape[0]
        ):
            raise SCGOValidationError(
                "FixBondLengths bond_lengths must have shape "
                f"({self.pairs.shape[0]},), got {tuple(self.bond_lengths.shape)}"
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
            self.fixed_atom_indices = _empty_long(target_device)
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
                else _empty_long(target_device)
            )
            self._fixed_system_idx: torch.Tensor | None = (
                _as_tensor(
                    _fixed_system_idx, dtype=torch.long, device=target_device
                ).reshape(-1)
                if _fixed_system_idx is not None
                else _empty_long(target_device)
            )
            n_fixed = int(self.fixed_atom_indices.numel())
            if (
                int(self._fixed_local_idx.numel()) != n_fixed
                or int(self._fixed_system_idx.numel()) != n_fixed
            ):
                raise SCGOValidationError(
                    "FixBondLengths _fixed_local_idx and _fixed_system_idx lengths "
                    f"must match fixed_atom_indices ({n_fixed}), got "
                    f"{int(self._fixed_local_idx.numel())} and "
                    f"{int(self._fixed_system_idx.numel())}"
                )
        elif self.fixed_atom_indices.numel() == 0 and (
            self.pairs.shape[0] == 0 or bool((self._system_idx == 0).all())
        ):
            self._local_pairs = self.pairs.clone()
            self._fixed_local_idx = self.fixed_atom_indices.clone()
            self._fixed_system_idx = torch.zeros_like(self.fixed_atom_indices)
        else:
            self._local_pairs = None
            self._fixed_local_idx = None
            self._fixed_system_idx = None
        self._permuted = bool(_permuted)
        self.tolerance = float(tolerance)
        maxiter_i = int(maxiter)
        if maxiter_i < 1:
            raise SCGOValidationError(
                f"FixBondLengths maxiter must be >= 1, got {maxiter!r}"
            )
        self.maxiter = maxiter_i
        self._is_diagonal: bool = False
        self._mic_cache = _TensorVersionCache()
        self._inv_mass_cache = _TensorVersionCache()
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
            self.fixed_atom_indices = valid_fixed
            self._fixed_system_idx = sys_idx_all[valid_fixed]
            self._fixed_local_idx = valid_fixed - offsets[self._fixed_system_idx]
        else:
            self._fixed_local_idx = _empty_long(self.pairs.device)
            self._fixed_system_idx = _empty_long(self.pairs.device)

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
            if self._local_pairs is None and self.pairs.shape[0] > 0:
                raise SCGORuntimeError(
                    "TorchSimFixBondLengths cannot remap permuted system_idx "
                    "without local pair indices; construct via "
                    "build_torchsim_fixbondlengths_from_ase_batch or pass _local_pairs."
                )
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
                self.fixed_atom_indices = self._fixed_local_idx
            self._permuted = True
        elif self._local_pairs is not None:
            # Even when system_idx values are fixed points (e.g. state[[2, 1, 0]]
            # with bonds only in system 1), surrounding systems can shift atom offsets.
            self._permuted = True
        self._system_idx = new_sys

    def _ensure_resolved(self, state: Any) -> None:
        """Recompute global pair and fixed-atom indices after a permuted SimState slice."""
        if not self._permuted:
            self._capture_local_indices(state)
            return
        if self._local_pairs is None:
            raise SCGORuntimeError(
                "TorchSimFixBondLengths cannot resolve permuted indices without "
                "local pair indices."
            )
        if not hasattr(state, "n_atoms_per_system"):
            raise SCGORuntimeError(
                "TorchSimFixBondLengths cannot resolve permuted indices because "
                "state lacks n_atoms_per_system."
            )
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
            self.fixed_atom_indices = _empty_long(self.pairs.device)
        self._permuted = False
        self._refresh_diagonal_flag()

    def get_removed_dof(self, state: Any) -> torch.Tensor:
        """One degree of freedom removed per movable constrained bond, per system."""
        counts = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
        if self.pairs.shape[0] == 0:
            return counts
        self._ensure_resolved(state)
        idx = self.system_idx.to(device=state.device)
        if self.fixed_atom_indices.numel() > 0:
            fixed = self.fixed_atom_indices.to(device=state.device)
            pairs_dev = self.pairs.to(device=state.device)
            both_fixed = torch.isin(pairs_dev, fixed).all(dim=1)
            idx = idx[~both_fixed]
            if idx.numel() == 0:
                return counts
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
        cache_key = (
            n_atoms,
            dtype,
            device,
            self.fixed_atom_indices._version,
            int(self.fixed_atom_indices.numel()),
        )
        hit, cached = self._inv_mass_cache.get(cache_key, (self.fixed_atom_indices,))
        if hit:
            return cached
        inv_mass = torch.ones((n_atoms, 1), dtype=dtype, device=device)
        if self.fixed_atom_indices.numel() > 0:
            fixed = self.fixed_atom_indices.to(device=device)
            valid_fixed = fixed[(fixed >= 0) & (fixed < n_atoms)]
            if valid_fixed.numel() > 0:
                inv_mass[valid_fixed] = 0.0
        return self._inv_mass_cache.put(cache_key, (self.fixed_atom_indices,), inv_mass)

    def _prepare_mic_context(
        self,
        state: Any,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None
    ):
        """Precompute per-bond cell completion, inverse, PBC mask, and 27 MIC shifts."""
        if self.pairs.shape[0] == 0:
            return None
        raw_pbc = state.pbc
        if isinstance(raw_pbc, bool) and not raw_pbc:
            return None
        cell_t = state.cell
        if cell_t is None:
            return None
        raw_pbc_is_tensor = isinstance(raw_pbc, torch.Tensor)
        if raw_pbc_is_tensor:
            pbc_key: Any = (raw_pbc._version, tuple(raw_pbc.shape))
        elif isinstance(raw_pbc, bool):
            pbc_key = raw_pbc
        else:
            pbc_key = tuple(bool(x) for x in np.asarray(raw_pbc).ravel())
        cache_key = (
            cell_t._version,
            tuple(cell_t.shape),
            pbc_key,
            self._system_idx._version,
            tuple(self._system_idx.shape),
            dtype,
            device,
        )
        cache_objs = (cell_t, raw_pbc if raw_pbc_is_tensor else None, self._system_idx)
        hit, cached = self._mic_cache.get(cache_key, cache_objs)
        if hit:
            return cached

        row_cells = cell_t.mT.to(dtype=dtype, device=device)
        pbc = normalize_pbc_tensor(raw_pbc, int(row_cells.shape[0]), device)
        if not bool(pbc.any()):
            return self._mic_cache.put(cache_key, cache_objs, None)
        present = torch.linalg.vector_norm(row_cells, dim=-1) > _CELL_VECTOR_NORM_TOL
        effective_pbc = pbc & present
        if not bool(effective_pbc.any()):
            return self._mic_cache.put(cache_key, cache_objs, None)
        masked_rows = torch.where(
            effective_pbc.unsqueeze(-1), row_cells, torch.zeros_like(row_cells)
        )
        completed_cols = _complete_cell(masked_rows, effective_pbc).mT
        cells_inv = torch.linalg.inv(completed_cols)

        sys_idx = self._system_idx.to(device=device)
        b_cols = completed_cols[sys_idx]
        b_inv = cells_inv[sys_idx]
        b_pbc = effective_pbc[sys_idx]

        offsets = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype)
        zero = torch.zeros(1, device=device, dtype=dtype)
        axis_pbc = b_pbc.any(dim=0)
        axis_grids = [offsets if bool(axis_pbc[k].item()) else zero for k in range(3)]
        grid = torch.cartesian_prod(*axis_grids)
        shifts_m = grid.unsqueeze(0) * b_pbc.unsqueeze(1).to(dtype)
        cart_shifts = torch.bmm(shifts_m, b_cols.mT)
        bond_arange = torch.arange(int(self.pairs.shape[0]), device=device)
        return self._mic_cache.put(
            cache_key, cache_objs, (b_cols, b_inv, b_pbc, cart_shifts, bond_arange)
        )

    def _bond_deltas(
        self,
        positions: torch.Tensor,
        state: Any,
        *,
        mic_ctx: Any = _UNSET,
    ) -> torch.Tensor:
        """MIC displacements from atom i to j for every constrained bond."""
        if mic_ctx is _UNSET:
            self._ensure_resolved(state)
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        dr = positions[j] - positions[i]
        if dr.shape[0] == 0:
            return dr
        if mic_ctx is _UNSET:
            mic_ctx = self._prepare_mic_context(state, dtype=dr.dtype, device=dr.device)
        if mic_ctx is None:
            return dr
        b_cols, b_inv, b_pbc, cart_shifts, bond_arange = mic_ctx
        dr_frac = torch.bmm(b_inv, dr.unsqueeze(-1)).squeeze(-1)
        dr_frac = dr_frac - torch.where(
            b_pbc, torch.round(dr_frac), torch.zeros_like(dr_frac)
        )
        dr_base = torch.bmm(b_cols, dr_frac.unsqueeze(-1)).squeeze(-1)
        candidates = dr_base.unsqueeze(1) + cart_shifts
        best_idx = (candidates * candidates).sum(dim=-1).argmin(dim=1)
        return candidates[bond_arange, best_idx]

    def _bond_directions(
        self,
        positions: torch.Tensor,
        state: Any,
        *,
        mic_ctx: Any = _UNSET,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(distance, valid, unit MIC direction)`` for every bond."""
        deltas = self._bond_deltas(positions, state, mic_ctx=mic_ctx)
        dist = torch.linalg.norm(deltas, dim=1)
        valid = (dist > _BOND_LENGTH_MIN_TOL) & torch.isfinite(dist)
        safe_dist = torch.where(valid, dist, torch.ones_like(dist)).unsqueeze(1)
        direction = torch.where(
            valid.unsqueeze(1), deltas / safe_dist, torch.zeros_like(deltas)
        )
        return dist, valid, direction

    def _apply_gram(
        self,
        vec: torch.Tensor,
        direction: torch.Tensor,
        inv_mass: torch.Tensor,
        *,
        atom_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``(J W J^T) @ vec`` without materializing the Gram matrix."""
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        weighted_dir = vec.unsqueeze(1) * direction
        if atom_buf is None:
            atom_buf = torch.zeros(
                (inv_mass.shape[0], 3),
                dtype=direction.dtype,
                device=direction.device,
            )
        else:
            atom_buf.zero_()
        atom_buf.index_add_(0, j, weighted_dir)
        atom_buf.index_add_(0, i, -weighted_dir)
        atom_buf.mul_(inv_mass)
        return ((atom_buf[j] - atom_buf[i]) * direction).sum(dim=1)

    def _scatter_bond_forces(
        self,
        lam: torch.Tensor,
        active_dir: torch.Tensor,
        inv_mass: torch.Tensor,
        target: torch.Tensor,
        *,
        atom_buf: torch.Tensor | None = None,
    ) -> None:
        """Accumulate mass-weighted bond Lagrange corrections into ``target`` in place."""
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        corr = lam.unsqueeze(1) * active_dir
        if atom_buf is None:
            delta = torch.zeros_like(target)
        else:
            delta = atom_buf
            delta.zero_()
        delta.index_add_(0, i, corr)
        delta.index_add_(0, j, -corr)
        delta.mul_(inv_mass)
        target.add_(delta)

    def _solve_lagrange_multipliers(
        self,
        rhs: torch.Tensor,
        direction: torch.Tensor,
        inv_mass: torch.Tensor,
        active: torch.Tensor,
        *,
        tol: float,
        maxiter: int,
        atom_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve ``(J W J^T) lambda = rhs`` with Jacobi-preconditioned CG."""
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        diag = inv_mass[i, 0] + inv_mass[j, 0]
        inv_diag = torch.where(
            active, 1.0 / diag.clamp_min(_SOLVER_ZERO_TOL), torch.zeros_like(diag)
        )
        lam = torch.zeros_like(rhs)
        r = torch.where(active, rhs, torch.zeros_like(rhs))
        if self._is_diagonal:
            return inv_diag * r
        zero_t = torch.zeros((), dtype=rhs.dtype, device=rhs.device)
        if atom_buf is None:
            atom_buf = torch.empty(
                (inv_mass.shape[0], 3), dtype=direction.dtype, device=direction.device
            )
        z = inv_diag * r
        p = z.clone()
        rz_old = torch.dot(r, z)
        for step_idx in range(maxiter):
            ap = self._apply_gram(p, direction, inv_mass, atom_buf=atom_buf)
            p_ap = torch.dot(p, ap)
            valid_step = (p_ap > _SOLVER_ZERO_TOL) & (rz_old > _SOLVER_ZERO_TOL)
            alpha = torch.where(
                valid_step, rz_old / p_ap.clamp_min(_SOLVER_ZERO_TOL), zero_t
            )
            lam.addcmul_(p, alpha)
            r.addcmul_(ap, alpha, value=-1.0)
            z = inv_diag * r
            rz_new = torch.dot(r, z)
            if (
                step_idx % _PCG_RESIDUAL_CHECK_CADENCE
                == _PCG_RESIDUAL_CHECK_CADENCE - 1
                or step_idx == maxiter - 1
            ):
                keep_going = (
                    valid_step & (r.abs().max() > tol) & (rz_new > _SOLVER_ZERO_TOL)
                )
                if not bool(keep_going.item()):
                    break
            valid_beta = valid_step & (rz_new > _SOLVER_ZERO_TOL)
            beta = torch.where(
                valid_beta, rz_new / rz_old.clamp_min(_SOLVER_ZERO_TOL), zero_t
            )
            p.mul_(beta).add_(z)
            rz_old = rz_new
        return lam

    def _solver_setup(
        self, n_atoms: int, *, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, float, int]:
        inv_mass = self._inv_mass_weights(n_atoms, dtype=dtype, device=device)
        eff_tol = max(self.tolerance, float(torch.finfo(dtype).eps) * _SOLVER_EPS_SCALE)
        return inv_mass, eff_tol, max(self.maxiter, _PCG_MIN_MAXITER)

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
        inv_mass, eff_tol, cg_maxiter = self._solver_setup(
            new_positions.shape[0],
            dtype=new_positions.dtype,
            device=new_positions.device,
        )
        base_active = ((inv_mass[i, 0] + inv_mass[j, 0]) > 0.0) & torch.isfinite(
            targets
        )
        mic_ctx = self._prepare_mic_context(
            state, dtype=new_positions.dtype, device=new_positions.device
        )
        atom_buf = None if self._is_diagonal else torch.empty_like(new_positions)
        # Disjoint bonds do not couple; one projection along the bond vector is
        # analytically exact and skips per-step GPU->CPU residual syncs.
        n_iters = 1 if self._is_diagonal else self.maxiter
        for _ in range(n_iters):
            dist, valid, direction = self._bond_directions(
                new_positions, state, mic_ctx=mic_ctx
            )
            active = valid & base_active
            err = torch.where(active, dist - targets, torch.zeros_like(dist))
            if not self._is_diagonal and float(err.abs().max().item()) <= eff_tol:
                break
            active_dir = torch.where(
                active.unsqueeze(1), direction, torch.zeros_like(direction)
            )
            lam = self._solve_lagrange_multipliers(
                err,
                active_dir,
                inv_mass,
                active,
                tol=eff_tol * _SHAKE_PCG_TOL_FACTOR,
                maxiter=cg_maxiter,
                atom_buf=atom_buf,
            )
            self._scatter_bond_forces(
                lam, active_dir, inv_mass, new_positions, atom_buf=atom_buf
            )

    def adjust_forces(self, state: Any, forces: torch.Tensor) -> None:
        """Project out bond-stretching force components via RATTLE (PCG)."""
        if self.pairs.shape[0] == 0:
            return
        self._ensure_resolved(state)
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inv_mass, eff_tol, cg_maxiter = self._solver_setup(
            forces.shape[0],
            dtype=forces.dtype,
            device=forces.device,
        )
        _dist, valid, direction = self._bond_directions(state.positions, state)
        direction = direction.to(dtype=forces.dtype, device=forces.device)
        valid = valid.to(device=forces.device)
        movable = (inv_mass[i, 0] + inv_mass[j, 0]) > 0.0
        # Mask fixed-atom forces before scaling so NaN * 0.0 on a fixed partner
        # never poisons rhs and disables constraints on mobile endpoints.
        safe_forces = torch.where(inv_mass > 0.0, forces, 0.0)
        rel = safe_forces[j] * inv_mass[j] - safe_forces[i] * inv_mass[i]
        rhs = (rel * direction).sum(dim=1)
        active = valid & movable & torch.isfinite(rhs)
        active_dir = torch.where(
            active.unsqueeze(1), direction, torch.zeros_like(direction)
        )
        lam = self._solve_lagrange_multipliers(
            rhs,
            active_dir,
            inv_mass,
            active,
            tol=eff_tol,
            maxiter=cg_maxiter,
        )
        # inv_mass is already the binary {0, 1} mobile mask on forces.dtype/device.
        self._scatter_bond_forces(lam, active_dir, inv_mass, forces)

    def _make_filtered(
        self,
        pairs: torch.Tensor,
        bond_lengths: torch.Tensor,
        system_idx: torch.Tensor,
        fixed_atom_indices: torch.Tensor,
        *,
        local_pairs: torch.Tensor | None = None,
        fixed_local_idx: torch.Tensor | None = None,
        fixed_system_idx: torch.Tensor | None = None,
        permuted: bool = False,
        device: torch.device | None = None,
    ) -> Self:
        return type(self)(
            pairs,
            bond_lengths,
            system_idx,
            fixed_atom_indices=fixed_atom_indices,
            tolerance=self.tolerance,
            maxiter=self.maxiter,
            device=self.pairs.device if device is None else device,
            _local_pairs=local_pairs,
            _fixed_local_idx=fixed_local_idx,
            _fixed_system_idx=fixed_system_idx,
            _permuted=permuted,
        )

    def _pack_selected_fixed(
        self,
        system_mask: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Filter local/global fixed-atom tables against ``system_mask`` (and optional ``atom_mask``)."""
        dev = self.pairs.device
        fixed_local = self._fixed_local_idx
        fixed_sys = self._fixed_system_idx
        if fixed_local is None or fixed_sys is None or fixed_local.numel() == 0:
            empty = _empty_long(dev)
            return empty, empty, empty
        fixed_keep = system_mask[fixed_sys]
        if atom_mask is not None:
            fixed_keep = fixed_keep & atom_mask[self.fixed_atom_indices]
        kept_local = fixed_local[fixed_keep]
        packed_sys = _mask_constraint_indices(fixed_sys[fixed_keep], system_mask)
        packed_global = (
            _mask_constraint_indices(self.fixed_atom_indices[fixed_keep], atom_mask)
            if atom_mask is not None
            else kept_local
        )
        return kept_local, packed_sys, packed_global

    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Keep surviving bonds and pack pair/system indices into the filtered state."""
        if self.pairs.shape[0] == 0:
            return None
        dev = self.pairs.device
        if atom_mask.device != dev:
            atom_mask = atom_mask.to(dev)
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
            kept_fixed_local, packed_fixed_sys, _ = self._pack_selected_fixed(
                system_mask
            )
            return self._make_filtered(
                kept_local_pairs,
                self.bond_lengths[keep],
                packed_systems,
                kept_fixed_local,
                local_pairs=kept_local_pairs,
                fixed_local_idx=kept_fixed_local,
                fixed_system_idx=packed_fixed_sys,
                permuted=True,
            )

        keep = atom_mask[self.pairs].all(dim=1) & system_mask[self._system_idx]
        if not keep.any():
            return None
        packed_pairs = _mask_constraint_indices(
            self.pairs[keep].reshape(-1), atom_mask
        ).reshape(-1, 2)
        packed_systems = _mask_constraint_indices(self._system_idx[keep], system_mask)
        kept_local_pairs_opt: torch.Tensor | None = None
        kept_fixed_local_opt: torch.Tensor | None = None
        packed_fixed_sys_opt: torch.Tensor | None = None
        can_keep_local = self._local_pairs is not None and (
            self.fixed_atom_indices.numel() == 0
            or (
                self._fixed_local_idx is not None
                and self._fixed_system_idx is not None
                and self._fixed_local_idx.numel() == self.fixed_atom_indices.numel()
            )
        )
        if can_keep_local and self._local_pairs is not None:
            kept_local_pairs_opt = self._local_pairs[keep]
            kept_fixed_local_opt, packed_fixed_sys_opt, packed_fixed = (
                self._pack_selected_fixed(system_mask, atom_mask)
            )
        else:
            packed_fixed = (
                _mask_constraint_indices(self.fixed_atom_indices, atom_mask)
                if self.fixed_atom_indices.numel() > 0
                else self.fixed_atom_indices
            )
        return self._make_filtered(
            packed_pairs,
            self.bond_lengths[keep],
            packed_systems,
            packed_fixed,
            local_pairs=kept_local_pairs_opt,
            fixed_local_idx=kept_fixed_local_opt,
            fixed_system_idx=packed_fixed_sys_opt,
        )

    def select_sub_constraint(
        self, atom_idx: torch.Tensor, sys_idx: int
    ) -> Self | None:
        """Keep bonds for ``sys_idx`` and renumber atoms to local indices."""
        if self.pairs.shape[0] == 0:
            return None
        dev = self.pairs.device
        if atom_idx.device != dev:
            atom_idx = atom_idx.to(dev)
        sys_mask = self._system_idx == sys_idx
        if not bool(sys_mask.any()):
            return None
        if self._local_pairs is not None:
            cand_pairs = self._local_pairs[sys_mask]
            n_sub_atoms = int(atom_idx.numel())
            keep = ((cand_pairs >= 0) & (cand_pairs < n_sub_atoms)).all(dim=1)
            local_pairs = cand_pairs[keep]
            if local_pairs.shape[0] == 0:
                return None
            fixed_local = self._fixed_local_idx
            fixed_sys = self._fixed_system_idx
            if (
                fixed_local is not None
                and fixed_sys is not None
                and fixed_local.numel() > 0
            ):
                cand_fixed = fixed_local[fixed_sys == sys_idx]
                local_fixed = cand_fixed[(cand_fixed >= 0) & (cand_fixed < n_sub_atoms)]
            else:
                local_fixed = _empty_long(dev)
        else:
            pairs = self.pairs[sys_mask]
            atom_idx_long = atom_idx.to(device=dev, dtype=torch.long).reshape(-1)
            keep = torch.isin(pairs, atom_idx_long).all(dim=1)
            pairs = pairs[keep]
            if pairs.shape[0] == 0:
                return None
            sorted_atoms, order = torch.sort(atom_idx_long)
            local_pairs = order[torch.searchsorted(sorted_atoms, pairs)]
            kept_fixed = (
                self.fixed_atom_indices[
                    torch.isin(self.fixed_atom_indices, atom_idx_long)
                ]
                if self.fixed_atom_indices.numel() > 0
                else _empty_long(dev)
            )
            local_fixed = (
                order[torch.searchsorted(sorted_atoms, kept_fixed)]
                if kept_fixed.numel() > 0
                else _empty_long(dev)
            )
        return self._make_filtered(
            local_pairs,
            self.bond_lengths[sys_mask][keep],
            torch.zeros(local_pairs.shape[0], dtype=torch.long, device=dev),
            local_fixed,
            local_pairs=local_pairs,
            fixed_local_idx=local_fixed,
            fixed_system_idx=torch.zeros_like(local_fixed),
        )

    def reindex(self, atom_offset: int, system_offset: int) -> TorchSimFixBondLengths:
        """Return a copy with global atom/system indices shifted."""
        return self._make_filtered(
            self.pairs + atom_offset,
            self.bond_lengths,
            self._system_idx + system_offset,
            self.fixed_atom_indices + atom_offset,
            local_pairs=self._local_pairs,
            fixed_local_idx=self._fixed_local_idx,
            fixed_system_idx=(
                self._fixed_system_idx + system_offset
                if self._fixed_system_idx is not None
                else None
            ),
            permuted=self._permuted,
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
        has_local = all(
            c._local_pairs is not None
            and c._fixed_local_idx is not None
            and c._fixed_system_idx is not None
            for c in bond_constraints
        )
        any_permuted = any(c._permuted for c in bond_constraints)
        if any_permuted and not has_local:
            raise SCGORuntimeError(
                f"{cls.__name__}.merge cannot merge permuted constraints when any "
                "constraint lacks local pair indices."
            )
        local_pairs = (
            torch.cat(
                [
                    cast_t
                    for c in bond_constraints
                    if (cast_t := c._local_pairs) is not None
                ]
            )
            if has_local
            else None
        )
        fixed_local = (
            torch.cat(
                [
                    cast_t
                    for c in bond_constraints
                    if (cast_t := c._fixed_local_idx) is not None
                ]
            )
            if has_local
            else None
        )
        fixed_sys = (
            torch.cat(
                [
                    cast_t
                    for c in bond_constraints
                    if (cast_t := c._fixed_system_idx) is not None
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
            _permuted=any_permuted,
        )

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> TorchSimFixBondLengths:
        """Return a copy with all internal tensors moved to *device*/*dtype*."""
        return self._make_filtered(
            self.pairs.to(device=device),
            self.bond_lengths.to(device=device, dtype=dtype),
            self._system_idx.to(device=device),
            self.fixed_atom_indices.to(device=device),
            local_pairs=(
                self._local_pairs.to(device=device)
                if self._local_pairs is not None
                else None
            ),
            fixed_local_idx=(
                self._fixed_local_idx.to(device=device)
                if self._fixed_local_idx is not None
                else None
            ),
            fixed_system_idx=(
                self._fixed_system_idx.to(device=device)
                if self._fixed_system_idx is not None
                else None
            ),
            permuted=self._permuted,
            device=device,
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

    @classmethod
    def from_cpu_rep(
        cls,
        cpu_rep: Any,
        *,
        dtype: torch.dtype,
        device: torch.device | None,
    ) -> _GpuGroupRepEntry:
        return cls(
            ops=torch.as_tensor(cpu_rep.ops, dtype=dtype, device=device),
            perms=torch.as_tensor(cpu_rep.perms, dtype=torch.long, device=device),
            center=torch.as_tensor(cpu_rep.center, dtype=dtype, device=device),
            n_atoms=cpu_rep.n_atoms,
            removed_dof=cpu_rep.removed_dof,
        )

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
        packed_offsets = (
            [0, *itertools.accumulate(len(zs) for zs in self.atomic_numbers[:-1])]
            if self.atomic_numbers
            else []
        )
        self.system_offsets = (
            packed_offsets
            if system_offsets is None
            else [int(o) for o in system_offsets]
        )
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
        self._sys_idx_host: list[int] = [int(s) for s in sys_t.detach().cpu().tolist()]
        self._offsets_stale = bool(_offsets_stale)
        if local_offsets is not None:
            self._local_offsets = [int(o) for o in local_offsets]
            if len(self._local_offsets) != len(self.atomic_numbers):
                raise SCGOValidationError(
                    "TorchSimPointGroupProjection local_offsets length must match "
                    "atomic_numbers."
                )
        elif not self.atomic_numbers:
            self._local_offsets = []
        elif len(self.atomic_numbers) == 1 and self._sys_idx_host[0] == 0:
            self._local_offsets = [self.system_offsets[0]]
        elif len(self.atomic_numbers) == 1:
            if self.system_offsets[0] != 0:
                raise SCGOValidationError(
                    "TorchSimPointGroupProjection requires explicit local_offsets "
                    "when a single entry has non-zero system_idx and system_offsets."
                )
            self._local_offsets = [0]
        else:
            if self.system_offsets != packed_offsets or self._sys_idx_host != list(
                range(len(self.atomic_numbers))
            ):
                raise SCGOValidationError(
                    "TorchSimPointGroupProjection requires explicit local_offsets "
                    "when system_offsets do not match packed cumulative "
                    "atomic_numbers lengths."
                )
            self._local_offsets = [0] * len(self.atomic_numbers)
        self._device = device
        self._bucket_cache_store = _TensorVersionCache()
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
        if self.system_offsets:
            # Unconditionally mark offsets stale so fixed-point permuted slices
            # (e.g. state[[2, 1, 0]] when only system 1 has a projection) recompute
            # atom offsets from the new state's n_atoms_per_system.
            self._offsets_stale = True
            self._bucket_cache_store.clear()
        self._system_idx = new_sys
        self._sys_idx_host = [int(s) for s in new_sys.detach().cpu().tolist()]

    def _entry_start(self, entry_idx: int, sys_atom_starts: list[int] | None) -> int:
        if not self._offsets_stale:
            return self.system_offsets[entry_idx]
        if sys_atom_starts is None:
            raise SCGORuntimeError(
                "TorchSimPointGroupProjection offsets are stale after system_idx "
                "permutation and state lacks n_atoms_per_system."
            )
        return (
            sys_atom_starts[self._sys_idx_host[entry_idx]]
            + self._local_offsets[entry_idx]
        )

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
        *,
        target_device: torch.device | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> _GpuGroupRepEntry | None:
        rep = self._reps[entry_idx]
        target_dev = ref_positions.device if target_device is None else target_device
        target_dt = ref_positions.dtype if target_dtype is None else target_dtype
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
        gpu_rep = _GpuGroupRepEntry.from_cpu_rep(
            cpu_rep, dtype=target_dt, device=target_dev
        )
        self._reps[entry_idx] = gpu_rep
        return gpu_rep

    def get_removed_dof(self, state: Any) -> torch.Tensor:
        removed = [0] * int(state.n_systems)
        if not self.atomic_numbers:
            return torch.tensor(removed, dtype=torch.long, device=state.device)
        sys_starts = self._system_atom_starts(state) if self._offsets_stale else None
        ref_pos = getattr(state, "positions", None)
        for entry_idx, zs in enumerate(self.atomic_numbers):
            if not zs:
                continue
            sys_id = self._sys_idx_host[entry_idx]
            if sys_id < 0 or sys_id >= len(removed):
                continue
            rep = self._reps[entry_idx]
            if rep is None and isinstance(ref_pos, torch.Tensor):
                start = self._entry_start(entry_idx, sys_starts)
                rep = self._ensure_entry_rep(entry_idx, ref_pos, start, start + len(zs))
                if rep is None:
                    raise SCGORuntimeError(
                        f"TorchSimPointGroupProjection({self.point_group!r}) could not "
                        f"build a symmetry representation for entry {entry_idx} "
                        f"(system {sys_id})."
                    )
            if rep is not None:
                removed[sys_id] += int(rep.removed_dof)
        return torch.tensor(removed, dtype=torch.long, device=state.device)

    def _collect_buckets(
        self,
        state: Any,
        *,
        target_device: torch.device | None = None,
        target_dtype: torch.dtype | None = None,
        fallback_positions: torch.Tensor | None = None,
    ) -> dict[tuple[int, int], list[tuple[int, int, _GpuGroupRepEntry]]]:
        sys_starts = self._system_atom_starts(state) if self._offsets_stale else None
        buckets: dict[tuple[int, int], list[tuple[int, int, _GpuGroupRepEntry]]] = {}
        for entry_idx, zs in enumerate(self.atomic_numbers):
            if not zs:
                continue
            start = self._entry_start(entry_idx, sys_starts)
            end = start + len(zs)
            rep = self._ensure_entry_rep(
                entry_idx,
                state.positions,
                start,
                end,
                target_device=target_device,
                target_dtype=target_dtype,
            )
            if rep is None and fallback_positions is not None:
                rep = self._ensure_entry_rep(
                    entry_idx,
                    fallback_positions,
                    start,
                    end,
                    target_device=target_device,
                    target_dtype=target_dtype,
                )
            if rep is None:
                raise SCGORuntimeError(
                    f"TorchSimPointGroupProjection({self.point_group!r}) could not "
                    f"build a symmetry representation for entry {entry_idx}."
                )
            buckets.setdefault((int(rep.ops.shape[0]), rep.n_atoms), []).append(
                (start, end, rep)
            )
        return buckets

    @staticmethod
    def _unpack_bucket_batch(
        items: list[tuple[int, int, _GpuGroupRepEntry]],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx_slices = torch.cat(
            [torch.arange(s, e, dtype=torch.long, device=device) for s, e, _ in items]
        )
        centers = torch.stack([it[2].center for it in items], dim=0)
        ops_b = torch.stack([it[2].ops for it in items], dim=0)
        perms_b = torch.stack([it[2].perms for it in items], dim=0)
        b_idx = torch.arange(len(items), device=device)[:, None, None]
        return idx_slices, centers, ops_b, perms_b, b_idx

    @staticmethod
    def _reynolds_average(
        vec_b: torch.Tensor,
        ops_b: torch.Tensor,
        perms_b: torch.Tensor,
        b_idx: torch.Tensor,
    ) -> torch.Tensor:
        return torch.einsum("bgni,bgji->bgnj", vec_b[b_idx, perms_b], ops_b).mean(dim=1)

    @classmethod
    def _project_bucket_positions(
        cls,
        pos_b: torch.Tensor,
        centers: torch.Tensor,
        ops_b: torch.Tensor,
        perms_b: torch.Tensor,
        b_idx: torch.Tensor,
    ) -> torch.Tensor:
        return centers[:, None, :] + cls._reynolds_average(
            pos_b - centers[:, None, :], ops_b, perms_b, b_idx
        )

    def _get_packed_buckets(
        self,
        state: Any,
        *,
        target_device: torch.device,
        target_dtype: torch.dtype,
        fallback_positions: torch.Tensor | None = None,
    ) -> list[
        tuple[
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]:
        """Return cached pre-stacked bucket tensors to avoid per-step GPU->CPU syncs."""
        sys_idx = getattr(state, "system_idx", None)
        can_cache = isinstance(sys_idx, torch.Tensor) or not self._offsets_stale
        mode_key: tuple[Any, ...] | None = (
            (sys_idx._version, tuple(sys_idx.shape))
            if isinstance(sys_idx, torch.Tensor)
            else None
        )
        base_key = (mode_key, self._offsets_stale, target_device, target_dtype)
        all_reps = all(r is not None for r in self._reps)
        cache_objs = (sys_idx if isinstance(sys_idx, torch.Tensor) else None,)
        if can_cache:
            hit, cached = self._bucket_cache_store.get(
                (*base_key, all_reps), cache_objs
            )
            if hit:
                return cached

        buckets = self._collect_buckets(
            state,
            target_device=target_device,
            target_dtype=target_dtype,
            fallback_positions=fallback_positions,
        )
        packed = [
            (len(items), n_atoms, *self._unpack_bucket_batch(items, target_device))
            for (_g_order, n_atoms), items in buckets.items()
        ]
        if not can_cache:
            return packed
        all_reps_after = all(r is not None for r in self._reps)
        return self._bucket_cache_store.put(
            (*base_key, all_reps_after), cache_objs, packed
        )

    @staticmethod
    def _gather_state_positions(
        state_positions: torch.Tensor,
        idx_slices: torch.Tensor,
        batch_n: int,
        n_atoms: int,
        target: torch.Tensor,
    ) -> torch.Tensor:
        src_idx = (
            idx_slices
            if state_positions.device == idx_slices.device
            else idx_slices.to(state_positions.device)
        )
        return (
            state_positions[src_idx]
            .view(batch_n, n_atoms, 3)
            .to(device=target.device, dtype=target.dtype)
        )

    def adjust_positions(self, state: Any, new_positions: torch.Tensor) -> None:
        if not self.atomic_numbers:
            return
        packed = self._get_packed_buckets(
            state,
            target_device=new_positions.device,
            target_dtype=new_positions.dtype,
            fallback_positions=new_positions,
        )
        for batch_n, n_atoms, idx_slices, centers, ops_b, perms_b, b_idx in packed:
            pos_b = new_positions[idx_slices].view(batch_n, n_atoms, 3)  # (B, N, 3)
            proj = self._project_bucket_positions(pos_b, centers, ops_b, perms_b, b_idx)

            finite_ok = torch.isfinite(pos_b).all(dim=(1, 2))
            max_asym = torch.linalg.norm(pos_b - proj, dim=-1).amax(dim=1)
            valid = finite_ok & (max_asym <= MAX_ASYMMETRIC_STEP_A)
            if n_atoms >= 2:
                dist = torch.cdist(proj, proj)
                dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
                min_d = dist.amin(dim=(1, 2))
                valid = valid & (min_d >= MIN_ORBIT_SEPARATION_A)

            prev_b = self._gather_state_positions(
                state.positions, idx_slices, batch_n, n_atoms, new_positions
            )
            final_b = torch.where(valid[:, None, None], proj, prev_b)
            new_positions[idx_slices] = final_b.reshape(-1, 3)

    def adjust_forces(self, state: Any, forces: torch.Tensor) -> None:
        if not self.atomic_numbers:
            return
        packed = self._get_packed_buckets(
            state,
            target_device=forces.device,
            target_dtype=forces.dtype,
        )
        off_thresh = orbit_off_manifold_threshold(self.tol)
        # On CUDA, checking bool(tensor.any()) forces a per-step host sync; gate
        # diagnostics behind DEBUG on GPU while keeping the on-device torch.where
        # guard active unconditionally.
        should_diagnose = (
            logger.isEnabledFor(logging.DEBUG)
            if forces.device.type == "cuda"
            else logger.isEnabledFor(logging.WARNING)
        )
        for batch_n, n_atoms, idx_slices, centers, ops_b, perms_b, b_idx in packed:
            pos_b = self._gather_state_positions(
                state.positions, idx_slices, batch_n, n_atoms, forces
            )
            f_b = forces[idx_slices].view(batch_n, n_atoms, 3)
            pos_proj = self._project_bucket_positions(
                pos_b, centers, ops_b, perms_b, b_idx
            )
            pos_finite = torch.isfinite(pos_b).all(dim=(1, 2))
            f_finite = torch.isfinite(f_b).all(dim=(1, 2))
            both_finite = pos_finite & f_finite
            max_dev = torch.linalg.norm(pos_b - pos_proj, dim=-1).amax(dim=1)
            on_manifold = both_finite & (max_dev <= off_thresh)

            if should_diagnose:
                if bool((~both_finite).any()):
                    n_nonfinite = int((~both_finite).sum().item())
                    logger.warning(
                        "TorchSimPointGroupProjection(%s) encountered non-finite "
                        "positions or forces in %d system(s); leaving forces untouched.",
                        self.point_group,
                        n_nonfinite,
                    )
                off_manifold_finite = both_finite & (~on_manifold)
                if bool(off_manifold_finite.any()):
                    worst_dev = float(max_dev[off_manifold_finite].amax().item())
                    n_off = int(off_manifold_finite.sum().item())
                    logger.warning(
                        "TorchSimPointGroupProjection(%s) detected %d off-manifold "
                        "system(s) (max_dev=%.3f A > %.3f A); leaving forces unprojected.",
                        self.point_group,
                        n_off,
                        worst_dev,
                        off_thresh,
                    )

            f_proj = self._reynolds_average(f_b, ops_b, perms_b, b_idx)
            # Only apply Reynolds projection to finite, on-manifold systems; preserve
            # original forces on non-finite or off-manifold entries so optimizers
            # never falsely converge at fmax == 0.
            forces[idx_slices] = torch.where(
                on_manifold[:, None, None], f_proj, f_b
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
        mask_list = mask.tolist()
        sys_mask_list = sys_mask.tolist()
        dropped_atoms_before = torch.cumsum(~mask, dim=0).tolist()
        dropped_systems_before = torch.cumsum(~sys_mask, dim=0).tolist()
        kept_zs: list[list[int]] = []
        kept_offsets: list[int] = []
        kept_local_offsets: list[int] = []
        kept_sys_idx: list[int] = []
        kept_reps: list[_GpuGroupRepEntry | None] = []
        n_atoms = len(mask_list)
        n_sys = len(sys_mask_list)
        for entry_idx, zs in enumerate(self.atomic_numbers):
            sys_id = self._sys_idx_host[entry_idx]
            if sys_id < 0 or sys_id >= n_sys or not sys_mask_list[sys_id]:
                continue
            if len(zs) == 0:
                continue
            if not self._offsets_stale:
                start = self.system_offsets[entry_idx]
                end = start + len(zs)
                if start < 0 or end > n_atoms or not all(mask_list[start:end]):
                    continue
                new_start = start - int(dropped_atoms_before[start])
            else:
                new_start = self._local_offsets[entry_idx]
            new_sys_id = sys_id - int(dropped_systems_before[sys_id])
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
        try:
            entry_idx = self._sys_idx_host.index(int(sys_idx))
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
            _offsets_stale=self._offsets_stale,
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
            _offsets_stale=any(c._offsets_stale for c in pg_constraints),
        )

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> TorchSimPointGroupProjection:
        target_device = device if device is not None else self._device
        moved_reps = [
            rep.to(device=target_device, dtype=dtype) if rep is not None else None
            for rep in self._reps
        ]
        return type(self)(
            self.atomic_numbers,
            self.point_group,
            tol=self.tol,
            system_offsets=self.system_offsets,
            system_idx=self.system_idx.to(device=target_device),
            local_offsets=self._local_offsets,
            device=target_device,
            _representations=moved_reps,
            _offsets_stale=self._offsets_stale,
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
    snap_in_place: bool = False,
) -> TorchSimPointGroupProjection | None:
    """Build a batch point-group projection from ASE structures (core slice).

    When ``snap_in_place`` is True, each supported structure's core coordinates
    are snapped in place onto the symmetrized positions before returning.
    """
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
    sys_ids: list[int] = []
    reps_all: list[_GpuGroupRepEntry | None] = []
    batch_offset = 0
    for sys_i, atoms in enumerate(atoms_list):
        start, end = resolve_core_bounds(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        core_zs = [int(z) for z in atoms.get_atomic_numbers()[start:end]]
        n_atoms_sys = len(atoms)
        if not core_zs:
            batch_offset += n_atoms_sys
            continue
        built = build_point_group_representation(
            core_zs,
            atoms.get_positions()[start:end],
            pg,
            tol=tol,
        )
        if built is None:
            logger.warning(
                "Skipping TorchSim point-group constraint %r for system %d: "
                "geometry does not support the target point group within tol=%g.",
                pg,
                sys_i,
                tol,
            )
            batch_offset += n_atoms_sys
            continue
        cpu_rep, sym_pos = built
        if snap_in_place:
            pos = atoms.get_positions()
            pos[start:end] = sym_pos
            atoms.set_positions(pos, apply_constraint=False)
        zs_all.append(core_zs)
        offsets.append(batch_offset + start)
        local_offsets.append(start)
        sys_ids.append(sys_i)
        reps_all.append(
            _GpuGroupRepEntry.from_cpu_rep(cpu_rep, dtype=target_dtype, device=device)
        )
        batch_offset += n_atoms_sys
    if not zs_all:
        return None
    return TorchSimPointGroupProjection(
        zs_all,
        pg,
        tol=tol,
        system_offsets=offsets,
        system_idx=sys_ids,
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
        indices normalized into ``[0, len(atoms))`` before adding ``offset``;
        out-of-range indices raise ``SCGOValidationError``) and ``lengths`` is a
        ``(n_bonds,)`` float64 tensor of target bond lengths (taken from the
        constraint's cached ``bondlengths`` when present, else measured from the
        current geometry).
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
        local_pairs = np.array(
            [
                [
                    normalize_atom_index(int(a), n_atoms, context="FixBondLengths"),
                    normalize_atom_index(int(b), n_atoms, context="FixBondLengths"),
                ]
                for a, b in raw_pairs.reshape(-1, 2)
            ],
            dtype=np.int64,
        )
        if np.any(local_pairs[:, 0] == local_pairs[:, 1]):
            raise SCGOValidationError(
                "FixBondLengths cannot constrain an atom to itself (a == b)."
            )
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

    Mirrors :func:`build_torchsim_fixatoms_from_ase_batch`: torch-sim does not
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
    target_dev = as_torch_device(device) if device is not None else None
    fixed_t = (
        _as_tensor(fixed_atom_indices, dtype=torch.long).reshape(-1)
        if fixed_atom_indices is not None
        else None
    )
    pairs_all: list[torch.Tensor] = []
    local_pairs_all: list[torch.Tensor] = []
    lengths_all: list[torch.Tensor] = []
    systems_all: list[torch.Tensor] = []
    fixed_global_all: list[torch.Tensor] = []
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
                f_global = fixed_t[in_sys].to(dtype=torch.long)
                if f_global.numel() > 0:
                    fixed_global_all.append(f_global)
                    fixed_local_all.append(f_global - offset)
                    fixed_sys_all.append(
                        torch.full(
                            (f_global.numel(),),
                            batch_idx,
                            dtype=torch.long,
                            device=f_global.device,
                        )
                    )
        offset += n_sys_atoms
    if not pairs_all:
        return None
    empty_long = _empty_long(None)
    return TorchSimFixBondLengths(
        torch.cat(pairs_all),
        torch.cat(lengths_all),
        torch.cat(systems_all),
        fixed_atom_indices=(
            torch.cat(fixed_global_all) if fixed_global_all else empty_long
        ),
        device=target_dev,
        _local_pairs=torch.cat(local_pairs_all),
        _fixed_local_idx=(
            torch.cat(fixed_local_all) if fixed_local_all else empty_long
        ),
        _fixed_system_idx=(torch.cat(fixed_sys_all) if fixed_sys_all else empty_long),
    )
