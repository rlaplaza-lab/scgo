"""Mutation that swaps atom groups between inner and outer radial shells."""

from __future__ import annotations


from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _try_swap_with_local_relief,
)
from scgo.ase_ga_patches.mutations._geometry import (
    IDENTITY_ATOL,
    swap_tag_group_centroids,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_swap_groups,
    _valid_swap_pairs,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import pairwise_distances as _geom_pairwise_distances

__all__ = ["ShellSwapMutation"]


class ShellSwapMutation(MutationOperator):
    """Swap atom groups between inner and outer radial shells.

    This targets alloy ordering directly by preferring swaps between groups with
    different chemical signatures and large radial separation.
    """

    descriptor = "ShellSwapMutation"

    def __init__(
        self,
        n_top: int | None,
        system_type: SystemType,
        inner_fraction: float = 0.33,
        outer_fraction: float = 0.33,
        *,
        blmin: Any = None,
        max_pair_trials: int = 12,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.inner_fraction = inner_fraction
        self.outer_fraction = outer_fraction
        self.max_pair_trials = max_pair_trials

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 0
        prepared = _prepare_swap_groups(self, atoms, unwrap_pbc=True)
        if prepared is None:
            return None
        (
            slab,
            top,
            orig_tags,
            _group_tags,
            _unique_tags,
            group_indices,
            group_symbols,
        ) = prepared

        positions = top.get_positions().copy()
        numbers = top.get_atomic_numbers()
        cell = top.get_cell()
        pbc = top.get_pbc()
        ctx = _MutationContext.from_operator(self, slab, top)

        centers = np.asarray(
            [np.mean(positions[indices], axis=0) for indices in group_indices]
        )
        radial_center = np.mean(centers, axis=0)
        com_dists = np.linalg.norm(centers - radial_center, axis=1)
        if len(slab) > 0 or self._policy.slab_is_search_target:
            # Coordination-shell coordinate on surfaces: buried/interface high-CN
            # atoms are inner, under-coordinated exposed shell atoms are outer.
            top_layer_info = ctx.top_slab_layer(self.surface_normal_axis)
            top_bond = ctx.top_slab_bond_thresh(self.surface_normal_axis)
            if top_layer_info is not None and top_bond is not None:
                env_pos = np.vstack([positions, top_layer_info[0]])
                b_mat = np.hstack([ctx.bond_thresh_matrix(), top_bond])
            else:
                env_pos = positions
                b_mat = ctx.bond_thresh_matrix()
            use_mic_cn = bool(self._policy.uses_surface) and bool(np.any(pbc))
            d_mat = _geom_pairwise_distances(
                positions, env_pos, cell=cell, pbc=pbc, use_mic=use_mic_cn
            )
            atom_cn = np.sum((d_mat <= b_mat) & (d_mat > 1e-8), axis=1).astype(float)
            group_cn = np.array(
                [float(np.mean(atom_cn[idxs])) for idxs in group_indices], dtype=float
            )
            if self._policy.slab_is_search_target:
                # For multi-layer alloy slabs, combine low-CN exposure with normal height
                # so top-layer vs subsurface swaps stay prioritized even under layer distortion.
                z_vals = centers[:, self.surface_normal_axis]
                z_span = max(float(np.ptp(z_vals)), 1.0)
                norm_z = (z_vals - float(np.min(z_vals))) / z_span
                radial_distances = -group_cn + 0.5 * norm_z
            else:
                norm_com = com_dists / max(float(np.max(com_dists)), 1.0)
                radial_distances = -group_cn + 0.15 * norm_com
        else:
            radial_distances = com_dists
        order = np.argsort(radial_distances)
        inner_count = max(
            1, min(len(order) - 1, int(np.ceil(len(order) * self.inner_fraction)))
        )
        outer_count = max(
            1, min(len(order) - 1, int(np.ceil(len(order) * self.outer_fraction)))
        )
        inner_groups = order[:inner_count]
        outer_groups = order[-outer_count:]

        raw_pairs = _valid_swap_pairs(
            self, orig_tags, group_indices, group_symbols, inner_groups, outer_groups
        ) or _valid_swap_pairs(self, orig_tags, group_indices, group_symbols)
        if not raw_pairs:
            return None
        candidate_pairs = [
            (abs(radial_distances[i] - radial_distances[j]), i, j) for i, j in raw_pairs
        ]

        n_trials = min(int(self.max_pair_trials), len(candidate_pairs))
        if n_trials <= 0:
            return None
        # Sample across the full candidate pool weighted by radial separation so
        # large-delta_r pairs are preferred without making pairs outside the top
        # max_pair_trials permanently unreachable.
        weights = np.array(
            [max(float(item[0]), 0.0) for item in candidate_pairs], dtype=float
        )
        pos_weights = weights[weights > 0.0]
        if pos_weights.size > 0:
            floor = 0.05 * float(np.mean(pos_weights))
            probs = weights + floor
            probs /= float(np.sum(probs))
            pair_order = self.rng.choice(
                len(candidate_pairs), size=n_trials, replace=False, p=probs
            )
        else:
            pair_order = self.rng.choice(
                len(candidate_pairs), size=n_trials, replace=False
            )

        can_local_relax = ctx.is_projectable(check_connectivity=False)
        already_gathered = bool(self.use_tags and np.any(pbc))

        for pair_idx in pair_order:
            self.last_attempt_count += 1
            _, left, right = candidate_pairs[pair_idx]
            new_positions = positions.copy()
            left_indices, right_indices = (
                group_indices[int(left)],
                group_indices[int(right)],
            )
            shift1, _shift2 = swap_tag_group_centroids(
                new_positions, left_indices, right_indices
            )
            # Coincident centers translate nothing. Try the next pair.
            if float(np.linalg.norm(shift1)) <= IDENTITY_ATOL:
                continue

            accepted = _try_swap_with_local_relief(
                ctx,
                new_positions,
                numbers,
                cell,
                pbc,
                orig_tags,
                left_indices,
                right_indices,
                can_local_relax=can_local_relax,
                already_gathered=already_gathered,
            )
            if accepted is None:
                continue
            return ctx.assemble_offspring(accepted, center_gas=True)

        return None
