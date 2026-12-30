"""Mutations that permute atom types between groups."""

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

__all__ = ["PermutationMutation"]


class PermutationMutation(MutationOperator):
    """Swap positions of chemically distinct atoms or rigid tag moieties."""

    descriptor = "PermutationMutation"

    def __init__(
        self,
        n_top: int | None,
        system_type: SystemType,
        probability: float = 0.33,
        *,
        blmin: Any = None,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.probability = probability

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Does the actual mutation.

        Candidate swap pairs are shuffled once and applied incrementally:
        a swap that introduces a steric clash is skipped (reverted) rather
        than triggering a full redraw of the swap set. The mutation fails
        only when no pair can be applied without a clash.
        """
        self.last_attempt_count = 0
        prepared = _prepare_swap_groups(self, atoms, unwrap_pbc=False)
        if prepared is None:
            return None
        slab, mobile_work, orig_tags, group_tags, unique_tags, group_indices, sym = (
            prepared
        )

        pos_ref = mobile_work.get_positions()
        num = mobile_work.get_atomic_numbers()
        cell = mobile_work.get_cell()
        pbc = mobile_work.get_pbc()

        swaps = int(np.ceil(len(unique_tags) * self.probability / 2.0))
        valid_pairs = _valid_swap_pairs(self, orig_tags, group_indices, sym)

        pos = pos_ref.copy()
        ctx = _MutationContext.from_operator(self, slab, mobile_work)
        already_gathered = self.use_tags
        n_swaps = min(swaps, len(valid_pairs))
        if n_swaps < 1:
            return None

        # Incremental application over a single shuffled pass of candidate pairs;
        # dissimilar-radius swaps get a local radial relief pass when blmin is set.
        can_local_relax = ctx.is_projectable(check_connectivity=False)
        applied = 0
        for pi_idx in self.rng.permutation(len(valid_pairs)):
            if applied >= n_swaps:
                break
            self.last_attempt_count += 1
            i, j = valid_pairs[int(pi_idx)]
            pos_before = pos.copy()
            ind1, ind2, shift1, _shift2 = swap_tag_group_centroids(
                pos, group_tags, unique_tags, i, j
            )
            if float(np.linalg.norm(shift1)) <= IDENTITY_ATOL:
                pos = pos_before
                continue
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
