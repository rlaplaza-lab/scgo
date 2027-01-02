"""Mutation that uniformly scales atom positions about the center of positions."""

from __future__ import annotations

from typing import Any, Unpack

import numpy as np
from ase import Atoms
from scipy.spatial.distance import pdist

from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    bond_threshold_for_zs,
    drag_attached_adsorbate_fragments,
    extract_rigid_moiety_targets,
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_mobile_target,
    resolve_op_connectivity_factor,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_PROJECTION_MARGIN,
    DEFAULT_RESCUE_MAX_STEPS,
    DEFAULT_SOFT_RELIEF_MAX_STEPS,
)
from scgo.initialization.atomic_radii import blmin_matrix
from scgo.initialization.geometry_helpers import feasible_isotropic_scale_bounds
from scgo.system_types import SystemType
from scgo.utils.geometry_math import triu_indices_cached

__all__ = ["BreathingMutation"]


class BreathingMutation(MutationOperator):
    """Uniformly scale target atom positions within the analytical ``[s_min, s_max]`` band."""

    descriptor = "BreathingMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
        *,
        max_inner_attempts: int = 8,
        min_scale_delta: float = 0.05,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.max_inner_attempts = max_inner_attempts
        self.min_scale_delta = float(min_scale_delta)

    def _effective_min_scale_delta(self) -> float:
        s_min = float(self.scale_min)
        s_max = float(self.scale_max)
        if s_max > 1.0 or s_min < 1.0:
            max_reach = max(abs(s_max - 1.0), abs(1.0 - s_min))
            return min(float(self.min_scale_delta), max_reach)
        return float(self.min_scale_delta)

    def _feasible_scale_bounds(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        distances: np.ndarray | None = None,
        req_matrix: np.ndarray | None = None,
        bond_thresh: np.ndarray | None = None,
    ) -> tuple[float, float] | None:
        """Compute ``(s_min, s_max)`` from condensed distances via shared MST bounds."""
        n_atoms = len(positions)
        if n_atoms <= 1:
            return float(self.scale_min), float(self.scale_max)

        dists = pdist(positions) if distances is None else distances
        if np.any(dists <= _NORM_EPS):
            return None

        iu, ju = triu_indices_cached(n_atoms)
        has_req = bool(self.blmin) or req_matrix is not None
        if has_req:
            req_blmin = (
                blmin_matrix(atomic_numbers, self.blmin)
                if req_matrix is None
                else req_matrix
            )
            d_min_condensed = req_blmin[iu, ju]
        else:
            d_min_condensed = np.zeros_like(dists)

        if self.allow_disconnected_mobile:
            inv_d_bond = np.zeros_like(dists)
        else:
            b_mat = (
                bond_threshold_for_zs(
                    atomic_numbers, resolve_op_connectivity_factor(self)
                )
                if bond_thresh is None
                else bond_thresh
            )
            inv_d_bond = 1.0 / np.maximum(b_mat[iu, ju], 1e-8)

        bounds = feasible_isotropic_scale_bounds(
            dists, d_min_condensed, inv_d_bond, n_atoms
        )
        if bounds is None:
            return None
        raw_min, raw_max = bounds
        lower = (
            max(float(self.scale_min), raw_min * (1.0 + 1e-6))
            if has_req
            else float(self.scale_min)
        )
        if self.allow_disconnected_mobile or raw_max < 1.0:
            # Parent subset is already disconnected (bottleneck > 1.0 => raw_max < 1.0)
            # or disconnected mobile is allowed: do not artificially shrink scale_max.
            upper = float(self.scale_max)
        else:
            upper = min(float(self.scale_max), max(lower, 0.998 * raw_max))
        return lower, upper

    def _candidate_scales_and_intervals(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        slab: Atoms,
        *,
        distances: np.ndarray | None = None,
        req_matrix: np.ndarray | None = None,
        bond_thresh: np.ndarray | None = None,
    ) -> tuple[list[float], list[tuple[float, float]]]:
        if distances is None and len(positions) > 1:
            distances = pdist(positions)
        bounds = self._feasible_scale_bounds(
            positions,
            atomic_numbers,
            distances=distances,
            req_matrix=req_matrix,
            bond_thresh=bond_thresh,
        )
        tol = 1e-9
        if bounds is None:
            return [], []
        feasible_lower, feasible_upper = bounds
        if not np.isfinite(feasible_lower) or feasible_lower > self.scale_max + tol:
            return [], []
        eff_min_delta = self._effective_min_scale_delta()
        con_hi = min(feasible_upper, 1.0 - eff_min_delta)
        exp_lo = max(feasible_lower, 1.0 + eff_min_delta)
        intervals: list[tuple[float, float]] = []
        groups: list[list[float]] = []

        for lo_b, hi_b, edge in (
            (feasible_lower, con_hi, feasible_lower),
            (exp_lo, feasible_upper, feasible_upper),
        ):
            if hi_b >= lo_b - tol:
                intervals.append((lo_b, hi_b))
                u = float(self.rng.uniform(0.25, 0.85))
                groups.append(
                    [lo_b + u * max(0.0, hi_b - lo_b), 0.5 * (lo_b + hi_b), edge]
                )
            else:
                groups.append([])

        if len(slab) == 0 and max(0.0, feasible_upper - 1.0) >= max(
            0.0, 1.0 - feasible_lower
        ):
            groups.reverse()

        candidates: list[float] = []
        for group in groups:
            for s in group:
                sf = float(s)
                if (
                    feasible_lower - tol <= sf <= feasible_upper + tol
                    and abs(sf - 1.0) >= max(eff_min_delta - tol, tol)
                    and all(abs(sf - prev) > 1e-6 for prev in candidates)
                ):
                    candidates.append(sf)

        return candidates[: max(1, int(self.max_inner_attempts))], intervals

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 0
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, num, cell, pbc, tags, mask = prepared
        if int(np.sum(mask)) <= 1:
            return None

        rigid_targets = extract_rigid_moiety_targets(
            pos,
            num,
            tags,
            mask,
            use_tags=self.use_tags,
            split_core_tag=self.split_core_tag,
        )
        if rigid_targets is None:
            return None
        rigid_moiety_groups, scale_ref_pos, scale_ref_num, cm = rigid_targets
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))

        targeting_all = rigid_moiety_groups is None and bool(np.all(mask))
        ref_dists = pdist(scale_ref_pos) if len(scale_ref_pos) > 1 else None
        if ref_dists is not None and bool(np.any(ref_dists <= _NORM_EPS)):
            return None
        ref_req = ctx.req_matrix() if (targeting_all and self.blmin) else None
        ref_bond = ctx.bond_thresh_matrix() if targeting_all else None
        scales, intervals = self._candidate_scales_and_intervals(
            scale_ref_pos,
            scale_ref_num,
            slab,
            distances=ref_dists,
            req_matrix=ref_req,
            bond_thresh=ref_bond,
        )
        eff_min_delta = self._effective_min_scale_delta()
        needs_proj = False
        if not scales:
            if not ctx.is_projectable(check_connectivity=ctx.check_connectivity):
                return None
            needs_proj = True
            d_s = eff_min_delta if eff_min_delta > 0.0 else 0.05
            scales = [
                min(float(self.scale_max), 1.0 + d_s),
                max(float(self.scale_min), 1.0 - d_s),
            ]
            intervals = []

        def _random_scale() -> float:
            lo, hi = intervals[int(self.rng.integers(len(intervals)))]
            return lo if hi <= lo + 1e-9 else float(self.rng.uniform(lo, hi))

        drag_adsorbates = (
            rigid_moiety_groups is None
            and not bool(np.all(mask))
            and bool(np.all(tags[mask] == 0))
            and bool(np.any(tags[~mask] > 0))
        )
        effective_movable_mask = mask | (tags > 0) if drag_adsorbates else mask
        failed_trials: list[tuple[bool, np.ndarray]] = []
        for scale in iter_budgeted_candidates(
            scales,
            _random_scale if intervals else None,
            max(1, int(self.max_inner_attempts)),
        ):
            self.last_attempt_count += 1
            if abs(float(scale) - 1.0) < max(eff_min_delta - 1e-9, 1e-9):
                continue
            new_pos = pos.copy()
            if rigid_moiety_groups is not None:
                for grp, g_com in zip(rigid_moiety_groups, scale_ref_pos, strict=True):
                    new_pos[grp] += (float(scale) - 1.0) * (g_com - cm)
            else:
                new_pos[mask] = cm + float(scale) * (pos[mask] - cm)
            if drag_adsorbates:
                drag_attached_adsorbate_fragments(
                    pos,
                    new_pos,
                    tags,
                    mask,
                    cell=cell,
                    pbc=pbc,
                    use_mic=ctx.use_mic and bool(np.any(pbc)),
                )
            new_pos = ctx.apply_surface_placement(
                new_pos,
                parent_pos=pos,
                movable_mask=effective_movable_mask,
                mode="seat",
            )
            if not moved_past_identity(pos, new_pos, cell=cell, pbc=pbc):
                continue
            has_clash = ctx.mobile_clashes_pos(
                new_pos, already_gathered=already_gathered
            )
            if not has_clash and ctx.preserves_connectivity_pos(new_pos):
                cand = ctx.build_mobile(new_pos, tags=tags)
                return ctx.assemble_offspring(cand, center_gas=True)
            failed_trials.append((has_clash, new_pos))

        if failed_trials:
            rescued = _rescue_best_candidate(
                ctx,
                failed_trials,
                movable_mask=effective_movable_mask,
                max_steps=(
                    DEFAULT_RESCUE_MAX_STEPS
                    if needs_proj
                    else DEFAULT_SOFT_RELIEF_MAX_STEPS
                ),
                margin=DEFAULT_PROJECTION_MARGIN,
                surface_mode="seat",
                try_fast_reconnect=False,
                already_gathered=already_gathered,
            )
            if rescued is not None:
                return ctx.assemble_offspring(rescued, center_gas=True)
        return None
