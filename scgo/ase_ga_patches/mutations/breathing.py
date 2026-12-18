"""Mutation that uniformly scales atom positions about the center of positions."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _IDENTITY_ATOL,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _prepare_mobile_target,
    _reanchor_positions_to_slab,
    _resolve_op_connectivity_factor,
    is_blmin_projectable,
    project_steric_and_connectivity,
    seat_positions_onto_slab,
)
from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.steric_scoring import _blmin_matrix
from scgo.system_types import SystemType
from scgo.system_types.connectivity_factor import (
    bond_threshold_cross_matrix,
    normalize_connectivity_factor,
)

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
        if n_atoms <= 1:
            return float(self.scale_min)

        distances = pdist(positions)
        if np.any(distances <= 1e-12):
            return float(np.inf)

        blmin_matrix = _blmin_matrix(atomic_numbers, self.blmin)
        required_condensed = blmin_matrix[np.triu_indices(n_atoms, k=1)]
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
        cf = normalize_connectivity_factor(_resolve_op_connectivity_factor(self))
        b_mat = bond_threshold_cross_matrix(radii, syms, radii, syms, cf)
        d_mat = squareform(pdist(positions))
        ratios = d_mat / np.maximum(b_mat, 1e-8)
        np.fill_diagonal(ratios, 0.0)
        mst = minimum_spanning_tree(ratios)
        if mst.nnz < n_atoms - 1:
            return float(self.scale_max)
        bottleneck = float(np.max(mst.data)) if mst.nnz > 0 else 0.0
        if bottleneck <= 1e-6 or bottleneck > 1.0:
            # Parent subset is already disconnected; do not artificially shrink scale_max.
            return float(self.scale_max)
        return 0.998 / bottleneck

    def _candidate_scales(
        self,
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        slab: Atoms,
    ) -> list[float]:
        feasible_lower = self._minimum_feasible_scale(positions, atomic_numbers)
        if not np.isfinite(feasible_lower):
            return []
        tol = 1e-9
        if feasible_lower > self.scale_max + tol:
            return [float(feasible_lower)]

        feasible_lower = max(float(self.scale_min), float(feasible_lower))
        mst_upper = self._maximum_connected_scale(positions, atomic_numbers)
        feasible_upper = min(
            float(self.scale_max), max(feasible_lower, float(mst_upper))
        )
        max_candidates = max(1, min(int(self.max_inner_attempts), 8))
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

        return candidates[:max_candidates]

    def mutate(self, atoms: Atoms) -> Atoms | None:
        prepared = _prepare_mobile_target(self, atoms)
        if prepared is None:
            return None
        slab, top, pos, num, cell, pbc, tags, mask = prepared
        if bool(np.any(pbc)):
            unwrapped = top.copy()
            unwrapped.set_constraint()
            gather_atoms_by_tag(
                unwrapped, skip_tag=periodic_sheet_tag_to_skip(self.system_type)
            )
            if not self._policy.slab_is_search_target:
                unwrap_mobile_cluster_pbc(unwrapped)
            top = unwrapped
            pos = top.get_positions()
        if int(np.sum(mask)) <= 1:
            self.last_attempt_count = 0
            return None

        target_tag_vals = np.unique(tags[mask])
        rigid_moiety_groups: list[np.ndarray] | None = None
        if (
            self.use_tags
            and len(target_tag_vals) >= 2
            and bool(np.all(target_tag_vals != 0))
        ):
            rigid_moiety_groups = [
                np.flatnonzero(mask & (tags == int(t_val))) for t_val in target_tag_vals
            ]
        if rigid_moiety_groups is not None:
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
        cf = _resolve_op_connectivity_factor(self)
        accept_kw = _accept_connected_kwargs(self, slab)

        self.last_attempt_count = 0
        scales = self._candidate_scales(scale_ref_pos, scale_ref_num, slab)
        needs_proj = False
        if not scales:
            if not np.isfinite(
                self._minimum_feasible_scale(scale_ref_pos, scale_ref_num)
            ):
                return None
            if not is_blmin_projectable(
                num,
                self.blmin,
                slab_numbers=slab.get_atomic_numbers()
                if self.test_dist_to_slab and len(slab) > 0
                else None,
                check_connectivity=accept_kw["check_connectivity"],
                connectivity_factor=cf,
            ):
                return None
            needs_proj = True
            d_s = max(float(self.min_scale_delta), 0.05)
            scales = [
                min(float(self.scale_max), 1.0 + d_s),
                max(float(self.scale_min), 1.0 - d_s),
            ]

        for scale in scales:
            self.last_attempt_count += 1
            if abs(float(scale) - 1.0) < self.min_scale_delta:
                continue
            new_pos = pos.copy()
            if rigid_moiety_groups is not None:
                for grp, g_com in zip(rigid_moiety_groups, scale_ref_pos, strict=True):
                    new_pos[grp] += (float(scale) - 1.0) * (g_com - cm)
            else:
                new_pos[mask] = cm + float(scale) * (pos[mask] - cm)
            if self._policy.uses_surface:
                new_pos = _reanchor_positions_to_slab(
                    pos, new_pos, slab, self.surface_normal_axis
                )
                if self.test_dist_to_slab and len(slab) > 0:
                    new_pos = seat_positions_onto_slab(
                        new_pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=cf,
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mask,
                    )
            if needs_proj:
                new_pos = project_steric_and_connectivity(
                    new_pos,
                    num,
                    self.blmin,
                    cell=cell,
                    pbc=pbc,
                    tags=tags,
                    use_tags=self.use_tags,
                    split_tag_zero=accept_kw["split_tag_zero"],
                    movable_mask=mask,
                    slab=slab
                    if (
                        self._policy.uses_surface
                        and self.test_dist_to_slab
                        and len(slab) > 0
                    )
                    else None,
                    test_dist_to_slab=self.test_dist_to_slab,
                    use_mic=bool(self._policy.uses_surface),
                    check_connectivity=accept_kw["check_connectivity"],
                    connectivity_factor=cf,
                    surface_normal_axis=self.surface_normal_axis,
                    max_steps=10,
                    margin=0.02,
                    rng=self.rng,
                )
                if (
                    self._policy.uses_surface
                    and self.test_dist_to_slab
                    and len(slab) > 0
                ):
                    new_pos = seat_positions_onto_slab(
                        new_pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=cf,
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mask,
                    )
                if np.allclose(new_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                    continue
            cand = Atoms(num, positions=new_pos, cell=cell, pbc=pbc, tags=tags)
            accepted = _accept_connected_candidate(top, cand, **accept_kw)
            if accepted is None and not needs_proj:
                proj_pos = project_steric_and_connectivity(
                    new_pos,
                    num,
                    self.blmin,
                    cell=cell,
                    pbc=pbc,
                    tags=tags,
                    use_tags=self.use_tags,
                    movable_mask=mask,
                    slab=slab
                    if (
                        self._policy.uses_surface
                        and self.test_dist_to_slab
                        and len(slab) > 0
                    )
                    else None,
                    test_dist_to_slab=self.test_dist_to_slab,
                    use_mic=bool(self._policy.uses_surface),
                    check_connectivity=True,
                    connectivity_factor=cf,
                    surface_normal_axis=self.surface_normal_axis,
                    max_steps=8,
                    margin=0.02,
                    rng=self.rng,
                )
                if (
                    self._policy.uses_surface
                    and self.test_dist_to_slab
                    and len(slab) > 0
                ):
                    proj_pos = seat_positions_onto_slab(
                        proj_pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=cf,
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mask,
                    )
                if not np.allclose(proj_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                    cand_p = Atoms(
                        num, positions=proj_pos, cell=cell, pbc=pbc, tags=tags
                    )
                    accepted = _accept_connected_candidate(top, cand_p, **accept_kw)
            if accepted is None:
                continue
            return slab + accepted
        return None
