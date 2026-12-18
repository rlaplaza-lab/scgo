"""Mutation that resolves steric clashes via the shared soft-sphere projector."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _IDENTITY_ATOL,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _expand_atomic_tag_zero,
    _mobile_clashes,
    _mobile_is_connected,
    is_blmin_projectable,
    project_steric_and_connectivity,
    split_slab_and_mobile,
)
from scgo.system_types import SystemType

__all__ = ["OverlapReliefMutation"]


class OverlapReliefMutation(MutationOperator):
    """Resolve steric clashes using ``project_steric_and_connectivity``."""

    descriptor = "OverlapReliefMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        n_sweeps: int = 4,
        jitter: float = 0.02,
        n_jitter_tries: int = 4,
        margin: float = 0.04,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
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
        )
        self.n_sweeps = n_sweeps
        self.jitter = jitter
        self.n_jitter_tries = n_jitter_tries
        self.margin = margin

    def mutate(self, atoms: Atoms) -> Atoms | None:
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        if n_mobile == 0:
            return None
        original_positions = top.get_positions()
        numbers = top.get_atomic_numbers()
        cell = top.get_cell()
        pbc = top.get_pbc()
        tags = top.get_tags()

        check_slab = bool(self.test_dist_to_slab and len(slab) > 0)
        accept_kwargs = _accept_connected_kwargs(self, slab)
        if not _mobile_clashes(
            top,
            blmin=self.blmin,
            slab=slab,
            test_dist_to_slab=check_slab,
            use_tags=self.use_tags,
            system_type=self.system_type,
            split_tag_zero=accept_kwargs["split_tag_zero"],
        ):
            return None

        use_mic = bool(self._policy.uses_surface) and bool(np.any(pbc))
        accept_kwargs["use_mic"] = use_mic
        check_conn = bool(
            accept_kwargs["check_connectivity"]
            and _mobile_is_connected(
                top,
                use_mic=use_mic,
                connectivity_factor=accept_kwargs["connectivity_factor"],
            )
        )
        if self.blmin and not is_blmin_projectable(
            numbers,
            self.blmin,
            slab_numbers=slab.get_atomic_numbers() if check_slab else None,
            check_connectivity=check_conn,
            connectivity_factor=accept_kwargs["connectivity_factor"],
        ):
            return None
        repaired_positions = project_steric_and_connectivity(
            original_positions,
            numbers,
            self.blmin,
            cell=cell,
            pbc=pbc,
            tags=tags,
            use_tags=self.use_tags,
            split_tag_zero=accept_kwargs["split_tag_zero"],
            slab=slab if check_slab else None,
            test_dist_to_slab=check_slab,
            use_mic=use_mic,
            check_connectivity=check_conn,
            connectivity_factor=accept_kwargs["connectivity_factor"],
            max_steps=max(4, int(self.n_sweeps)),
            margin=float(self.margin),
            max_displacement=1e6,
            rng=self.rng,
        )
        repair_changed = not np.allclose(
            repaired_positions,
            original_positions,
            rtol=0.0,
            atol=_IDENTITY_ATOL,
        )
        n_jitter_tries = max(0, int(self.n_jitter_tries)) if self.jitter > 0.0 else 0

        def _accept(trial_positions: np.ndarray) -> Atoms | None:
            if np.allclose(
                trial_positions, original_positions, rtol=0.0, atol=_IDENTITY_ATOL
            ):
                return None
            candidate = Atoms(
                numbers,
                positions=trial_positions,
                cell=cell,
                pbc=pbc,
                tags=tags,
            )
            if not self._policy.uses_surface:
                candidate.center()
            accepted = _accept_connected_candidate(top, candidate, **accept_kwargs)
            if accepted is None:
                return None
            return slab + accepted

        for _ in range(n_jitter_tries):
            trial_positions = repaired_positions.copy()
            if self.use_tags:
                eff_tags = (
                    _expand_atomic_tag_zero(tags) if self.split_core_tag else tags
                )
                for tag in np.unique(eff_tags):
                    select = np.where(eff_tags == tag)[0]
                    trial_positions[select] += self.rng.normal(
                        0.0,
                        self.jitter,
                        size=(1, 3),
                    )
            else:
                trial_positions += self.rng.normal(
                    0.0,
                    self.jitter,
                    size=trial_positions.shape,
                )
            accepted = _accept(trial_positions)
            if accepted is not None:
                return accepted

        if repair_changed:
            accepted = _accept(repaired_positions)
            if accepted is not None:
                return accepted
        return None
