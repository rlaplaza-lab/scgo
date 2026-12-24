"""Mutation that uniformly scales atom positions about the center of positions."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from scipy.spatial.distance import pdist, squareform

from scgo.ase_ga_patches.mutations import _common as _mutation_common
from scgo.ase_ga_patches.mutations._common import (
    DEFAULT_PROJECTION_MARGIN,
    DEFAULT_RESCUE_MAX_STEPS,
    IDENTITY_ATOL,
    MutationOperator,
    _MutationContext,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _prepare_mobile_target,
    _rescue_best_candidate,
    _rigid_moiety_unit_groups,
    iter_budgeted_candidates,
    project_steric_and_connectivity,
    resolve_op_connectivity_factor,
)
from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types import SystemType
from scgo.system_types.connectivity_factor import (
    bond_threshold_matrix,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import dense_mst_from_weights

__all__ = ["BreathingMutation"]


class BreathingMutation(MutationOperator):
    descriptor = "BreathingMutation"
    """Uniformly scale target atom positions within the analytical ``[s_min, s_max]`` band."""

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        max_inner_attempts: int = 8,
        surface_normal_axis: int = 2,
        min_scale_delta: float = 0.05,
    ) -> None:
        self._init_operator(
            verbose,
            rng,
            system_type,
            n_top=n_top,
            blmin=blmin,
            test_dist_to_slab=test_dist_to_slab,
            use_tags=use_tags,
            split_core_tag=split_core_tag,
            target_tags=target_tags,
            surface_normal_axis=surface_normal_axis,
        )
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.max_inner_attempts = max_inner_attempts
        self.min_scale_delta = float(min_scale_delta)
        self.last_attempt_count = 0

    def _minimum_feasible_scale(
        self, positions: np.ndarray, atomic_numbers: np.ndarray
    ) -> float:
        n_atoms = len(positions)
        if n_atoms <= 1 or not self.blmin:
            return float(self.scale_min)

        distances = pdist(positions)
        if np.any(distances <= 1e-12):
            return float(np.inf)

        req_blmin = blmin_matrix(atomic_numbers, self.blmin)
        required_condensed = req_blmin[np.triu_indices(n_atoms, k=1)]
        lower_bound = float(np.max(required_condensed / distances))
        return max(float(self.scale_min), lower_bound * (1.0 + 1e-6))

    def _maximum_connected_scale(
        self, positions: np.ndarray, atomic_numbers: np.ndarray
    ) -> float:
        """Analytical MST bond-preservation upper scale ``s_max_mst``."""
        n_atoms = len(positions)
        if n_atoms <= 1:
            return float(self.scale_max)
        z_list = [int(z) for z in atomic_numbers]
        radii = np.array([get_covalent_radius_by_z(z) for z in z_list], dtype=float)
        syms = [chemical_symbols[z] for z in z_list]
        cf = normalize_connectivity_factor(resolve_op_connectivity_factor(self))
        b_mat = bond_threshold_matrix(radii, syms, cf)
        d_mat = squareform(pdist(positions))
        ratios = d_mat / np.maximum(b_mat, 1e-8)
        np.fill_diagonal(ratios, np.inf)
        bottleneck, mst_edges = dense_mst_from_weights(ratios)
        if len(mst_edges) < n_atoms - 1 or not np.isfinite(bottleneck):
            return float(self.scale_max)
        if bottleneck <= 1e-6 or bottleneck > 1.0:
            # Parent subset is already disconnected; do not artificially shrink scale_max.
            return float(self.scale_max)
        return 0.998 / bottleneck

    def _candidate_scales_and_intervals(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        slab: Atoms,
    ) -> tuple[list[float], list[tuple[float, float]]]:
        feasible_lower = self._minimum_feasible_scale(positions, atomic_numbers)
        if not np.isfinite(feasible_lower):
            return [], []
        tol = 1e-9
        if feasible_lower > self.scale_max + tol:
            return [float(feasible_lower)], []

        feasible_lower = max(float(self.scale_min), float(feasible_lower))
        mst_upper = self._maximum_connected_scale(positions, atomic_numbers)
        feasible_upper = min(
            float(self.scale_max), max(feasible_lower, float(mst_upper))
        )
        max_candidates = max(1, int(self.max_inner_attempts))
        candidates: list[float] = []

        def append_candidate(scale: float) -> None:
            scale = float(scale)
            if scale < feasible_lower - tol or scale > feasible_upper + tol:
                return
            if abs(scale - 1.0) < max(self.min_scale_delta, tol):
                return
            for existing in candidates:
                if abs(scale - existing) <= 1e-6:
                    return
            candidates.append(scale)

        contraction_hi = min(feasible_upper, 1.0 - self.min_scale_delta)
        expansion_lo = max(feasible_lower, 1.0 + self.min_scale_delta)
        contraction_candidates: list[float] = []
        expansion_candidates: list[float] = []

        if contraction_hi >= feasible_lower - tol:
            u_c = float(self.rng.uniform(0.25, 0.85))
            contraction_candidates = [
                feasible_lower + u_c * max(0.0, contraction_hi - feasible_lower),
                0.5 * (feasible_lower + contraction_hi),
                feasible_lower,
            ]
        if feasible_upper >= expansion_lo - tol:
            u_e = float(self.rng.uniform(0.25, 0.85))
            expansion_candidates = [
                expansion_lo + u_e * max(0.0, feasible_upper - expansion_lo),
                0.5 * (expansion_lo + feasible_upper),
                feasible_upper,
            ]

        contraction_width = max(0.0, 1.0 - feasible_lower)
        expansion_width = max(0.0, feasible_upper - 1.0)
        if len(slab) > 0:
            ordered_groups = [contraction_candidates, expansion_candidates]
        elif expansion_width >= contraction_width:
            ordered_groups = [expansion_candidates, contraction_candidates]
        else:
            ordered_groups = [contraction_candidates, expansion_candidates]

        for group in ordered_groups:
            for scale in group:
                append_candidate(scale)

        intervals: list[tuple[float, float]] = []
        if contraction_hi >= feasible_lower - tol:
            intervals.append((feasible_lower, contraction_hi))
        if feasible_upper >= expansion_lo - tol:
            intervals.append((expansion_lo, feasible_upper))
        return candidates[:max_candidates], intervals

    def _candidate_scales(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        slab: Atoms,
    ) -> list[float]:
        return self._candidate_scales_and_intervals(positions, atomic_numbers, slab)[0]

    def mutate(self, atoms: Atoms) -> Atoms | None:
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, num, cell, pbc, tags, mask = prepared
        if int(np.sum(mask)) <= 1:
            self.last_attempt_count = 0
            return None

        rigid_moiety_groups = _rigid_moiety_unit_groups(
            tags, mask, use_tags=self.use_tags, split_core_tag=self.split_core_tag
        )
        if rigid_moiety_groups is not None:
            if len(rigid_moiety_groups) < 2:
                self.last_attempt_count = 0
                return None
            group_coms = np.array(
                [np.mean(pos[g], axis=0) for g in rigid_moiety_groups], dtype=float
            )
            group_nums = np.array(
                [int(num[g[0]]) for g in rigid_moiety_groups], dtype=int
            )
            cm = np.average(group_coms, axis=0)
            scale_ref_pos = group_coms
            scale_ref_num = group_nums
        else:
            cm = np.average(pos[mask], axis=0)
            scale_ref_pos = pos[mask]
            scale_ref_num = num[mask]
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))

        self.last_attempt_count = 0
        scales, intervals = self._candidate_scales_and_intervals(
            scale_ref_pos, scale_ref_num, slab
        )
        needs_proj = False
        if not scales:
            if not np.isfinite(
                self._minimum_feasible_scale(scale_ref_pos, scale_ref_num)
            ):
                return None
            if not ctx.is_projectable(check_connectivity=ctx.check_connectivity):
                return None
            needs_proj = True
            d_s = max(float(self.min_scale_delta), 0.05)
            scales = [
                min(float(self.scale_max), 1.0 + d_s),
                max(float(self.scale_min), 1.0 - d_s),
            ]
            intervals = []

        def _random_scale() -> float:
            lo, hi = intervals[int(self.rng.integers(len(intervals)))]
            return lo if hi <= lo + 1e-9 else float(self.rng.uniform(lo, hi))

        failed_trials: list[tuple[bool, np.ndarray]] = []
        for scale in iter_budgeted_candidates(
            scales,
            _random_scale if intervals else None,
            max(1, int(self.max_inner_attempts)),
        ):
            self.last_attempt_count += 1
            if abs(float(scale) - 1.0) < self.min_scale_delta:
                continue
            new_pos = pos.copy()
            if rigid_moiety_groups is not None:
                for grp, g_com in zip(rigid_moiety_groups, scale_ref_pos, strict=True):
                    new_pos[grp] += (float(scale) - 1.0) * (g_com - cm)
            else:
                new_pos[mask] = cm + float(scale) * (pos[mask] - cm)
            new_pos = ctx.apply_surface_placement(
                new_pos,
                parent_pos=pos,
                movable_mask=mask,
                mode="seat",
            )
            if np.allclose(new_pos, pos, rtol=0.0, atol=IDENTITY_ATOL):
                continue
            if (
                _accept_connected_candidate
                is _mutation_common._ORIGINAL_ACCEPT_CANDIDATE
            ):
                has_clash = ctx.mobile_clashes_pos(
                    new_pos, already_gathered=already_gathered
                )
                if not has_clash and ctx.preserves_connectivity_pos(new_pos):
                    cand = Atoms(num, positions=new_pos, cell=cell, pbc=pbc, tags=tags)
                    return ctx.assemble_offspring(cand)
            else:
                cand = Atoms(num, positions=new_pos, cell=cell, pbc=pbc, tags=tags)
                accepted = _accept_connected_candidate(
                    top, cand, **_accept_connected_kwargs(self, slab)
                )
                if accepted is not None:
                    return ctx.assemble_offspring(accepted)
                has_clash = ctx.mobile_clashes_pos(
                    new_pos, already_gathered=already_gathered
                )
            failed_trials.append((has_clash, new_pos))

        if failed_trials:
            rescued = _rescue_best_candidate(
                ctx,
                failed_trials,
                movable_mask=mask,
                max_steps=DEFAULT_RESCUE_MAX_STEPS if needs_proj else 8,
                margin=DEFAULT_PROJECTION_MARGIN,
                surface_mode="seat",
                try_fast_reconnect=False,
                check_connectivity_proj=(
                    ctx.check_connectivity if needs_proj else True
                ),
                require_projectable=not needs_proj and bool(self.blmin),
                already_gathered=already_gathered,
                project_fn=project_steric_and_connectivity,
                accept_fn=_accept_connected_candidate,
            )
            if rescued is not None:
                return ctx.assemble_offspring(rescued)
        return None
