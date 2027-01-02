"""Mutation that translates adsorbate atoms along surface lattice vectors."""

from __future__ import annotations

from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import _MutationContext
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _get_slab_top_layer,
    _pca_sorted_eigenvectors,
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_mobile_target,
)
from scgo.exceptions import SCGOValidationError
from scgo.system_types import SystemType
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
)

__all__ = ["InPlaneSlideMutation"]


class InPlaneSlideMutation(MutationOperator):
    """Translate target mobile atoms along surface lattice vectors with local z-clearance."""

    descriptor = "InPlaneSlideMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        *,
        max_displacement: float = 2.0,
        min_displacement: float | None = None,
        max_inner_attempts: int = 12,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        max_disp = float(max_displacement)
        min_disp = (
            min(1.0, max_disp) if min_displacement is None else float(min_displacement)
        )
        if max_disp < min_disp:
            raise SCGOValidationError(
                f"max_displacement ({max_disp}) must be >= min_displacement ({min_disp})"
            )
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.max_displacement = max_disp
        self.min_displacement = min_disp
        self.max_inner_attempts = max_inner_attempts

    def _candidate_shift_vectors(
        self,
        slab: Atoms,
        positions: np.ndarray,
        in_plane: list[int],
        *,
        cell: Any = None,
        top_layer: tuple[np.ndarray, list[str], np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        if self.max_displacement <= _NORM_EPS:
            return []
        cell_arr = np.asarray(slab.get_cell() if cell is None else cell, dtype=float)
        max_candidates = max(1, int(self.max_inner_attempts))
        positions_2d = positions[:, in_plane]
        directions: list[np.ndarray] = []

        if len(slab) > 0:
            layer_info = (
                top_layer
                if top_layer is not None
                else _get_slab_top_layer(slab, self.surface_normal_axis)
            )
            slab_ref_pos = (
                layer_info[0] if layer_info is not None else slab.get_positions()
            )
            raw_delta = np.mean(positions, axis=0) - slab_ref_pos
            if bool(np.any(slab.get_pbc())):
                raw_delta, _ = find_mic_fast(raw_delta, slab.get_cell(), slab.get_pbc())
            delta = raw_delta[:, in_plane]
            d_sq = np.sum(delta * delta, axis=1)
            nearest = np.argsort(d_sq)[: min(8, len(d_sq))]
            if len(nearest) > 0:
                w = 1.0 / np.maximum(d_sq[nearest], 1e-3)
                _append_unique_unit_vector(
                    directions, np.sum(delta[nearest] * w[:, None], axis=0)
                )

        lat_a, lat_b = cell_arr[in_plane[0], in_plane], cell_arr[in_plane[1], in_plane]
        na, nb = float(np.linalg.norm(lat_a)), float(np.linalg.norm(lat_b))
        ua, ub = (
            (lat_a / na, lat_b / nb)
            if (na > 1e-8 and nb > 1e-8)
            else (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        )
        for v in (ua, ub, ua + ub, ua - ub):
            _append_unique_unit_vector(directions, v)
        if len(positions_2d) > 1:
            for ax in _pca_sorted_eigenvectors(
                positions_2d - np.mean(positions_2d, axis=0), descending=True
            ):
                _append_unique_unit_vector(directions, ax)

        ordered: list[np.ndarray] = []
        if directions:
            d0 = directions[0]
            perp = np.array([-d0[1], d0[0]])
            for d in (d0, perp, -perp, -d0):
                _append_unique_unit_vector(ordered, d)
        for d in directions:
            _append_unique_unit_vector(ordered, d)
            _append_unique_unit_vector(ordered, -d)
        if len(ordered) > 2:
            c_end = min(4, len(ordered))
            c_tail, e_tail = list(range(1, c_end)), list(range(c_end, len(ordered)))
            self.rng.shuffle(c_tail)
            self.rng.shuffle(e_tail)
            ordered = [
                ordered[0],
                *(ordered[k] for k in c_tail),
                *(ordered[k] for k in e_tail),
            ]

        lo, hi = (
            self.min_displacement,
            max(self.min_displacement, self.max_displacement),
        )
        mags: list[float] = []
        for val in (float(self.rng.uniform(lo, hi)), lo, 0.5 * (lo + hi), hi):
            if (
                val > _NORM_EPS
                and val >= lo - 1e-9
                and all(abs(val - m) > 1e-8 for m in mags)
            ):
                mags.append(float(val))

        shifts: list[np.ndarray] = []
        batch_size = max(4, max_candidates // max(1, len(mags)))
        for start in range(0, max(1, len(ordered)), batch_size):
            for mag in mags:
                for direction in ordered[start : start + batch_size]:
                    shift = np.zeros(3, dtype=float)
                    shift[in_plane[0]] = mag * direction[0]
                    shift[in_plane[1]] = mag * direction[1]
                    if all(np.linalg.norm(prev - shift) > 1e-8 for prev in shifts):
                        shifts.append(shift)
                    if len(shifts) >= max_candidates:
                        return shifts
        return shifts

    def _random_shift_vector(self, in_plane: list[int]) -> np.ndarray:
        lo = max(_NORM_EPS, self.min_displacement)
        hi = max(lo, self.max_displacement)
        theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
        mag = lo if hi <= lo + 1e-9 else float(self.rng.uniform(lo, hi))
        shift = np.zeros(3, dtype=float)
        shift[in_plane[0]] = mag * float(np.cos(theta))
        shift[in_plane[1]] = mag * float(np.sin(theta))
        return shift

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 0
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, _num, cell, pbc, _tags, mask = prepared

        in_plane = [i for i in range(3) if i != self.surface_normal_axis]
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))
        can_lift = bool(self.test_dist_to_slab and len(slab) > 0)

        def _try_shift(shift: np.ndarray) -> Atoms | None:
            self.last_attempt_count += 1
            new_pos = pos.copy()
            new_pos[mask] += shift
            if not moved_past_identity(pos, new_pos, cell=cell, pbc=pbc):
                return None
            return ctx.try_accept_or_lift(
                new_pos,
                movable_mask=mask,
                can_lift=can_lift,
                already_gathered=already_gathered,
            )

        rand_shift_fn = (
            (lambda: self._random_shift_vector(in_plane))
            if self.max_displacement > _NORM_EPS
            else None
        )
        for shift in iter_budgeted_candidates(
            self._candidate_shift_vectors(
                slab,
                pos[mask],
                in_plane,
                cell=cell,
                top_layer=ctx.top_slab_layer(self.surface_normal_axis),
            ),
            rand_shift_fn,
            max(1, int(self.max_inner_attempts)),
        ):
            offspring = _try_shift(shift)
            if offspring is not None:
                return offspring
        return None
