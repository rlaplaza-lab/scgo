"""Mutation that swaps atom groups between inner and outer radial shells."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    IDENTITY_ATOL,
    MutationOperator,
    _MutationContext,
    _get_cached_slab_top_layer,
    _prepare_unwrapped_mobile,
    _select_target_group_tags,
    _try_swap_with_local_relief,
    resolve_op_connectivity_factor,
    swap_tag_group_centroids,
)
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.system_types import SystemType
from scgo.system_types.connectivity_factor import (
    bond_threshold_cross_matrix,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import pairwise_distances as _geom_pairwise_distances

__all__ = ["ShellSwapMutation"]


class ShellSwapMutation(MutationOperator):
    descriptor = "ShellSwapMutation"
    """Swap atom groups between inner and outer radial shells.

    This targets alloy ordering directly by preferring swaps between groups with
    different chemical signatures and large radial separation.
    """

    def __init__(
        self,
        n_top: int | None,
        system_type: SystemType,
        inner_fraction: float = 0.33,
        outer_fraction: float = 0.33,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        blmin: Any = None,
        max_pair_trials: int = 12,
        surface_normal_axis: int = 2,
        rng: Any = None,
        verbose: bool = False,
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
            surface_normal_axis=int(surface_normal_axis),
        )
        self.inner_fraction = inner_fraction
        self.outer_fraction = outer_fraction
        self.max_pair_trials = max_pair_trials

    def mutate(self, atoms: Atoms) -> Atoms | None:
        slab, top, N = _prepare_unwrapped_mobile(
            self,
            atoms,
            unwrap_pbc=True,
            gather_tags=self.use_tags,
            only_when_pbc=False,
        )
        if N == 0:
            return None

        orig_tags = top.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None

        positions = top.get_positions().copy()
        numbers = top.get_atomic_numbers()
        symbols = top.get_chemical_symbols()
        cell = top.get_cell()
        pbc = top.get_pbc()

        group_indices = []
        group_symbols = []
        group_centers = []
        for tag in unique_tags:
            indices = np.where(group_tags == tag)[0]
            group_indices.append(indices)
            group_symbols.append("".join(symbols[idx] for idx in indices))
            group_centers.append(np.mean(positions[indices], axis=0))

        if len(np.unique(group_symbols)) <= 1:
            return None

        centers = np.asarray(group_centers)
        radial_center = np.mean(centers, axis=0)
        com_dists = np.linalg.norm(centers - radial_center, axis=1)
        if len(slab) > 0:
            # Coordination-shell coordinate on surfaces: buried/interface high-CN
            # atoms are inner, under-coordinated exposed shell atoms are outer.
            cf = normalize_connectivity_factor(resolve_op_connectivity_factor(self))
            top_layer_info = _get_cached_slab_top_layer(slab, self.surface_normal_axis)
            mob_r = np.array([get_covalent_radius(s) for s in symbols], dtype=float)
            if top_layer_info is not None:
                top_pos, top_syms, r_top = top_layer_info
                env_pos = np.vstack([positions, top_pos])
                env_syms = symbols + top_syms
                env_r = np.concatenate([mob_r, r_top])
            else:
                env_pos = positions
                env_syms = symbols
                env_r = mob_r
            use_mic_cn = bool(self._policy.uses_surface) and bool(np.any(pbc))
            d_mat = _geom_pairwise_distances(
                positions, env_pos, cell=cell, pbc=pbc, use_mic=use_mic_cn
            )
            b_mat = bond_threshold_cross_matrix(mob_r, symbols, env_r, env_syms, cf)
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

        candidate_pairs = []
        for inner_idx in inner_groups:
            for outer_idx in outer_groups:
                if inner_idx == outer_idx:
                    continue
                if group_symbols[inner_idx] == group_symbols[outer_idx]:
                    continue
                radial_gap = abs(
                    radial_distances[inner_idx] - radial_distances[outer_idx]
                )
                candidate_pairs.append((radial_gap, inner_idx, outer_idx))

        if not candidate_pairs:
            for left in range(len(unique_tags)):
                for right in range(left + 1, len(unique_tags)):
                    if group_symbols[left] == group_symbols[right]:
                        continue
                    radial_gap = abs(radial_distances[left] - radial_distances[right])
                    candidate_pairs.append((radial_gap, left, right))

        if not candidate_pairs:
            return None

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        n_trials = min(int(self.max_pair_trials), len(candidate_pairs))
        if n_trials <= 0:
            return None
        pair_order = self.rng.permutation(n_trials) if n_trials > 1 else np.array([0])

        ctx = _MutationContext.from_operator(self, slab, top)
        can_local_relax = (
            ctx.is_projectable(check_connectivity=False)
            if self.blmin is not None
            else False
        )
        already_gathered = self.use_tags

        for pair_idx in pair_order:
            _, left, right = candidate_pairs[pair_idx]
            new_positions = positions.copy()
            left_indices, right_indices, shift1, _shift2 = swap_tag_group_centroids(
                new_positions, group_tags, unique_tags, int(left), int(right)
            )
            # Coincident centers translate nothing. Try the next pair.
            if float(np.linalg.norm(shift1)) <= IDENTITY_ATOL:
                continue

            if self.blmin is None:
                if not ctx.preserves_connectivity_pos(new_positions):
                    continue
                candidate = Atoms(
                    numbers,
                    positions=new_positions,
                    cell=cell,
                    pbc=pbc,
                    tags=orig_tags,
                )
                return ctx.assemble_offspring(candidate, center_gas=True)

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
                surface_normal_axis=self.surface_normal_axis,
                already_gathered=already_gathered,
            )
            if accepted is None:
                continue
            return ctx.assemble_offspring(accepted, center_gas=True)

        return None
