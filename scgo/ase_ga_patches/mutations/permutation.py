"""Mutations that permute atom types between groups."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _MutationContext,
    _prepare_unwrapped_mobile,
    _select_target_group_tags,
    _try_swap_with_local_relief,
    swap_tag_group_centroids,
)
from scgo.system_types import SystemType

__all__ = ["PermutationMutation"]


class PermutationMutation(MutationOperator):
    descriptor = "PermutationMutation"
    """Mutation that permutes a percentage of the atom types in the cluster.

    Parameters
    ----------
    n_top: Number of atoms optimized by the GA.

    probability: Fraction of the groups to be permuted; the number of
        pair swaps performed is ceil(n_groups * probability / 2).

    test_dist_to_slab: whether to also make sure that the distances
        between the atoms and the slab satisfy the blmin.

    use_tags: if True, the atomic tags will be used to preserve
        molecular identity. Permutations will then happen
        at the molecular level, i.e. swapping the center-of-
        positions of two moieties while preserving their
        internal geometries.

    blmin: Dictionary defining the minimum distance between atoms
        after the permutation. If equal to None (the default),
        no such check is performed.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    verbose: bool
        If True, forward verbose diagnostics to ASE (operator verbosity).

    """

    def __init__(
        self,
        n_top: int | None,
        system_type: SystemType,
        probability: float = 0.33,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        blmin: Any = None,
        rng: Any = None,
        verbose: bool = False,
        surface_normal_axis: int = 2,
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
        self.probability = probability

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Does the actual mutation.

        Candidate swap pairs are shuffled once and applied incrementally:
        a swap that introduces a steric clash is skipped (reverted) rather
        than triggering a full redraw of the swap set. The mutation fails
        only when no pair can be applied without a clash.
        """
        slab, mobile_work, N = _prepare_unwrapped_mobile(
            self,
            atoms,
            unwrap_pbc=False,
            gather_tags=self.use_tags,
            only_when_pbc=False,
        )
        if N == 0:
            return None
        orig_tags = mobile_work.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None

        pos_ref = mobile_work.get_positions()
        num = mobile_work.get_atomic_numbers()
        cell = mobile_work.get_cell()
        pbc = mobile_work.get_pbc()
        symbols = mobile_work.get_chemical_symbols()

        n = len(unique_tags)
        swaps = int(np.ceil(n * self.probability / 2.0))

        sym = []
        for tag in unique_tags:
            indices = np.where(group_tags == tag)[0]
            s = "".join([symbols[j] for j in indices])
            sym.append(s)

        # Permutations with one atom type are not valid - return None
        if len(np.unique(sym)) <= 1:
            return None

        # Pre-compute valid swap pairs: indices (i, j) where sym[i] != sym[j].
        valid_pairs = [
            (i, j)
            for i in range(len(unique_tags))
            for j in range(i + 1, len(unique_tags))
            if sym[i] != sym[j]
        ]

        pos = pos_ref.copy()
        ctx = _MutationContext.from_operator(self, slab, mobile_work)
        already_gathered = self.use_tags

        if self.blmin is None:
            # No steric model to validate against; apply the target number of
            # swaps while preserving mobile connectivity.
            n_swaps = min(swaps, len(valid_pairs))
            if n_swaps < 1:
                return None
            pair_indices = self.rng.choice(
                len(valid_pairs), size=n_swaps, replace=False
            )
            applied = 0
            for pi_idx in np.atleast_1d(pair_indices):
                i, j = valid_pairs[int(pi_idx)]
                ind1, ind2, shift1, shift2 = swap_tag_group_centroids(
                    pos, group_tags, unique_tags, i, j
                )
                if not ctx.preserves_connectivity_pos(pos):
                    pos[ind1] -= shift1
                    pos[ind2] -= shift2
                    continue
                applied += 1
            if applied < 1:
                return None
        else:
            # Incremental application over a single shuffled pass of the
            # candidate pairs; dissimilar-radius swaps get a local radial
            # relief pass before reverting if infeasible.
            n_swaps = min(swaps, len(valid_pairs))
            can_local_relax = ctx.is_projectable(check_connectivity=False)
            applied = 0
            for pi_idx in self.rng.permutation(len(valid_pairs)):
                if applied >= n_swaps:
                    break
                i, j = valid_pairs[int(pi_idx)]
                pos_before = pos.copy()
                ind1, ind2, _shift1, _shift2 = swap_tag_group_centroids(
                    pos, group_tags, unique_tags, i, j
                )
                accepted = _try_swap_with_local_relief(
                    ctx,
                    pos,
                    num,
                    cell,
                    pbc,
                    orig_tags,
                    ind1,
                    ind2,
                    can_local_relax=can_local_relax,
                    surface_normal_axis=self.surface_normal_axis,
                    already_gathered=already_gathered,
                )
                if accepted is None:
                    pos = pos_before
                    continue
                pos = accepted.get_positions()
                applied += 1

            if applied < 1:
                return None

        return ctx.assemble_offspring(
            Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags),
            center_gas=True,
        )
