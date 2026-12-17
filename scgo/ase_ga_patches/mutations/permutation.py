"""Mutations that permute atom types between groups."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms
from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _mobile_clashes,
    _preserves_mobile_connectivity,
    _resolve_op_connectivity_factor,
    _select_target_group_tags,
    is_blmin_projectable,
    project_steric_and_connectivity,
    split_slab_and_mobile,
    swap_tag_group_centroids,
)
from scgo.system_types import SystemType

__all__ = ["CustomPermutationMutation", "PermutationMutation"]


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
        target_tags: Any = None,
        blmin: Any = None,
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
            target_tags=target_tags,
        )
        self.probability = probability

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Does the actual mutation.

        Candidate swap pairs are shuffled once and applied incrementally:
        a swap that introduces a steric clash is skipped (reverted) rather
        than triggering a full redraw of the swap set. The mutation fails
        only when no pair can be applied without a clash.
        """
        slab, mobile, N = split_slab_and_mobile(atoms, self.n_top)
        if N == 0:
            return None
        mobile_work = mobile.copy()
        mobile_work.set_constraint()
        if self.use_tags:
            gather_atoms_by_tag(
                mobile_work,
                skip_tag=periodic_sheet_tag_to_skip(self.system_type),
            )
        orig_tags = mobile_work.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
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
        use_mic = bool(self._policy.uses_surface)
        conn_factor = _resolve_op_connectivity_factor(self)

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
                top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
                if not _preserves_mobile_connectivity(
                    mobile_work,
                    top,
                    use_mic=use_mic,
                    connectivity_factor=conn_factor,
                ):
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
            accept_kwargs = _accept_connected_kwargs(self, slab)
            can_local_relax = is_blmin_projectable(
                num,
                self.blmin,
                slab_numbers=slab.get_atomic_numbers()
                if self.test_dist_to_slab and len(slab) > 0
                else None,
            )
            applied = 0
            for pi_idx in self.rng.permutation(len(valid_pairs)):
                if applied >= n_swaps:
                    break
                i, j = valid_pairs[int(pi_idx)]
                pos_before = pos.copy()
                ind1, ind2, _shift1, _shift2 = swap_tag_group_centroids(
                    pos, group_tags, unique_tags, i, j
                )

                top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
                if (
                    _accept_connected_candidate(mobile_work, top, **accept_kwargs)
                    is None
                ):
                    if can_local_relax and _mobile_clashes(
                        top,
                        blmin=self.blmin,
                        slab=slab,
                        test_dist_to_slab=self.test_dist_to_slab,
                        use_tags=self.use_tags,
                        system_type=self.system_type,
                    ):
                        swap_mask = np.zeros(len(pos), dtype=bool)
                        swap_mask[ind1] = True
                        swap_mask[ind2] = True
                        relaxed_pos = project_steric_and_connectivity(
                            pos,
                            num,
                            self.blmin,
                            cell=cell,
                            pbc=pbc,
                            tags=orig_tags,
                            use_tags=self.use_tags,
                            movable_mask=swap_mask,
                            slab=slab
                            if self.test_dist_to_slab and len(slab) > 0
                            else None,
                            test_dist_to_slab=self.test_dist_to_slab,
                            use_mic=use_mic,
                            check_connectivity=False,
                            connectivity_factor=conn_factor,
                            max_steps=6,
                            margin=0.015,
                            rng=self.rng,
                        )
                        top_rel = Atoms(
                            num,
                            positions=relaxed_pos,
                            cell=cell,
                            pbc=pbc,
                            tags=orig_tags,
                        )
                        if (
                            _accept_connected_candidate(
                                mobile_work, top_rel, **accept_kwargs
                            )
                            is not None
                        ):
                            pos = relaxed_pos
                            applied += 1
                            continue
                    pos = pos_before
                    continue
                applied += 1

            if applied < 1:
                return None

        mutant = slab + Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
        # Apply centering only for gas-phase systems
        if not self._policy.uses_surface:
            mutant.center()
        return mutant


class CustomPermutationMutation(PermutationMutation):
    """PermutationMutation preset with a higher default swap probability and
    slab-distance testing disabled.
    """

    def __init__(
        self,
        n_top: int | None,
        system_type: SystemType,
        probability: float = 0.4,
        test_dist_to_slab: bool = False,
        use_tags: bool = False,
        target_tags: Any = None,
        blmin: Any = None,
        rng: Any = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            n_top,
            probability=probability,
            test_dist_to_slab=test_dist_to_slab,
            use_tags=use_tags,
            target_tags=target_tags,
            blmin=blmin,
            system_type=system_type,
            rng=rng,
            verbose=verbose,
        )
