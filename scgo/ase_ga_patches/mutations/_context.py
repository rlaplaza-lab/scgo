"""Per-mutation validation cache, slab-lift fallback, and steric/connectivity rescue."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_same_moiety_mask,
    gather_atoms_by_tag,
    mobile_self_clash_arrays,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _get_cached_slab_clash_checker,
    _get_slab_top_layer,
    _mutation_steric_score,
    _reanchor_positions_to_slab,
    _reconnect_mobile_components,
    bond_threshold_for_zs,
    is_blmin_projectable,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    _CONNECTIVITY_CHECKED_KEY,
    MutationOperator,
    _accept_connected_kwargs,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
    DEFAULT_PROJECTION_MARGIN,
    DEFAULT_RESCUE_MAX_STEPS,
    lift_positions_clear_of_slab,
    project_steric_and_connectivity,
    seat_positions_onto_slab,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types.connectivity_factor import (
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.system_types.policy import SystemType, slab_is_search_target
from scgo.utils.geometry_math import pairwise_distances as _geom_pairwise_distances


@dataclass
class _MutationContext:
    """Per-``mutate()`` validation cache avoiding repeated slab/connectivity/Atoms setup."""

    operator: MutationOperator
    slab: Atoms
    parent_mobile: Atoms
    blmin: Any
    test_dist_to_slab: bool
    use_tags: bool
    use_mic: bool
    check_connectivity: bool
    cf: NormalizedConnectivityFactor
    system_type: SystemType
    split_tag_zero: bool
    slab_checker: SlabClashChecker | None
    num: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    tags: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    cell: Any = None
    pbc: Any = None
    parent_pos: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=float)
    )
    _parent_connected: bool | None = None
    _projectable_cache: dict[bool, bool] = field(default_factory=dict)
    _req_matrix_cache: np.ndarray | None = None
    _same_moiety_cache: np.ndarray | None = None
    _bond_thresh_cache: np.ndarray | None = None
    _slab_req_cache: np.ndarray | None = None
    _top_slab_bond_cache: np.ndarray | None = None
    _top_slab_bond_axis: int | None = None

    @classmethod
    def from_operator(
        cls,
        operator: MutationOperator,
        slab: Atoms,
        parent_mobile: Atoms,
        *,
        use_mic_override: bool | None = None,
    ) -> _MutationContext:
        kw = _accept_connected_kwargs(operator, slab)
        cf = normalize_connectivity_factor(kw["connectivity_factor"])
        blmin = kw["blmin"]
        test_slab = bool(kw["test_dist_to_slab"])
        slab_checker = (
            _get_cached_slab_clash_checker(slab, blmin)
            if (blmin and test_slab and len(slab) > 0)
            else None
        )
        return cls(
            operator=operator,
            slab=slab,
            parent_mobile=parent_mobile,
            blmin=blmin,
            test_dist_to_slab=test_slab,
            use_tags=bool(kw["use_tags"]),
            use_mic=bool(kw["use_mic"])
            if use_mic_override is None
            else bool(use_mic_override),
            check_connectivity=bool(kw["check_connectivity"]),
            cf=cf,
            system_type=kw["system_type"],
            split_tag_zero=bool(kw["split_tag_zero"]),
            slab_checker=slab_checker,
            num=np.asarray(parent_mobile.get_atomic_numbers(), dtype=int),
            tags=np.asarray(parent_mobile.get_tags(), dtype=int),
            cell=parent_mobile.get_cell(),
            pbc=parent_mobile.get_pbc(),
            parent_pos=parent_mobile.get_positions(),
        )

    def req_matrix(self) -> np.ndarray:
        if self._req_matrix_cache is None:
            self._req_matrix_cache = blmin_matrix(self.num, self.blmin)
        return self._req_matrix_cache

    def same_moiety_mask(self) -> np.ndarray:
        if self._same_moiety_cache is None:
            self._same_moiety_cache = build_same_moiety_mask(
                self.tags, split_tag_zero=self.split_tag_zero
            )
        return self._same_moiety_cache

    def bond_thresh_matrix(self) -> np.ndarray:
        if self._bond_thresh_cache is None:
            self._bond_thresh_cache = bond_threshold_for_zs(self.num, self.cf)
        return self._bond_thresh_cache

    def slab_req_matrix(self) -> np.ndarray | None:
        if not self.blmin or len(self.slab) == 0:
            return None
        if self._slab_req_cache is None:
            self._slab_req_cache = blmin_matrix(
                self.num, self.blmin, self.slab.get_atomic_numbers()
            )
        return self._slab_req_cache

    def top_slab_bond_thresh(self, axis: int) -> np.ndarray | None:
        if len(self.slab) == 0:
            return None
        if self._top_slab_bond_cache is not None and self._top_slab_bond_axis == axis:
            return self._top_slab_bond_cache
        top_layer_info = _get_slab_top_layer(self.slab, axis)
        if top_layer_info is None:
            return None
        _top_pos, top_syms, r_top = top_layer_info
        self._top_slab_bond_cache = bond_threshold_for_zs(
            self.num, self.cf, other_radii=r_top, other_symbols=top_syms
        )
        self._top_slab_bond_axis = axis
        return self._top_slab_bond_cache

    def is_connected_pos(self, pos: np.ndarray) -> bool:
        """Fast array-first connectivity check using cached covalent bond matrix."""
        n = len(pos)
        if n < 2:
            return True
        d_mat = _geom_pairwise_distances(
            pos, cell=self.cell, pbc=self.pbc, use_mic=self.use_mic
        )
        adj = d_mat <= self.bond_thresh_matrix()
        visited = [False] * n
        visited[0] = True
        stack = [0]
        count = 1
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]).tolist():
                if not visited[v]:
                    visited[v] = True
                    count += 1
                    if count == n:
                        return True
                    stack.append(v)
        return count == n

    def parent_is_connected(self) -> bool:
        if self._parent_connected is None:
            self._parent_connected = self.is_connected_pos(self.parent_pos)
        return self._parent_connected

    def preserves_connectivity_pos(self, pos: np.ndarray) -> bool:
        if not self.check_connectivity:
            return True
        return self.is_connected_pos(pos) or not self.parent_is_connected()

    def self_clashes_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> bool:
        if not self.blmin or len(pos) < 2:
            return False
        check_pos = pos
        if self.use_tags and not already_gathered and bool(np.any(self.pbc)):
            cand = Atoms(
                self.num, positions=pos, cell=self.cell, pbc=self.pbc, tags=self.tags
            )
            gather_atoms_by_tag(
                cand,
                skip_tag=0 if slab_is_search_target(self.system_type) else None,
            )
            check_pos = cand.get_positions()
        return mobile_self_clash_arrays(
            self.num,
            check_pos,
            self.pbc,
            self.cell,
            self.blmin,
            req_matrix=self.req_matrix(),
            skip_mask=self.same_moiety_mask() if self.use_tags else None,
            tags=self.tags if self.use_tags else None,
            split_tag_zero=self.split_tag_zero,
        )

    def slab_clashes_pos(self, pos: np.ndarray) -> bool:
        return bool(
            self.slab_checker is not None
            and self.slab_checker.is_too_close(self.num, pos)
        )

    def mobile_clashes_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> bool:
        return self.self_clashes_pos(
            pos, already_gathered=already_gathered
        ) or self.slab_clashes_pos(pos)

    def classify_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> Literal["accepted", "slab_clash", "rejected"]:
        if self.self_clashes_pos(
            pos, already_gathered=already_gathered
        ) or not self.preserves_connectivity_pos(pos):
            return "rejected"
        return "slab_clash" if self.slab_clashes_pos(pos) else "accepted"

    def accept_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> Atoms | None:
        if self.mobile_clashes_pos(
            pos, already_gathered=already_gathered
        ) or not self.preserves_connectivity_pos(pos):
            return None
        return Atoms(
            self.num, positions=pos, cell=self.cell, pbc=self.pbc, tags=self.tags
        )

    def lift_clear_of_slab(
        self,
        pos: np.ndarray,
        *,
        movable_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lift ``pos`` along the surface normal using cached slab tables."""
        return lift_positions_clear_of_slab(
            pos,
            self.num,
            self.slab,
            self.blmin,
            surface_normal_axis=int(self.operator.surface_normal_axis),
            movable_mask=movable_mask,
            req_matrix=self.slab_req_matrix(),
            is_projectable=self.is_projectable(check_connectivity=False)
            if self.blmin
            else False,
        )

    def try_with_slab_lift(
        self,
        pos: np.ndarray,
        *,
        movable_mask: np.ndarray | None = None,
        already_gathered: bool = True,
        atol: float = 1e-12,
        count_attempt: bool = False,
    ) -> Atoms | None:
        """Lift a slab-clashing position clear of the slab and accept if valid."""
        if not self.blmin or len(self.slab) == 0:
            return None
        shifted = self.lift_clear_of_slab(pos, movable_mask=movable_mask)
        if np.allclose(shifted, pos, rtol=0.0, atol=atol):
            return None
        if count_attempt:
            self.operator.last_attempt_count += 1
        accepted = self.accept_pos(shifted, already_gathered=already_gathered)
        if accepted is None:
            return None
        return self.assemble_offspring(accepted)

    def apply_surface_placement(
        self,
        new_pos: np.ndarray,
        *,
        parent_pos: np.ndarray | None = None,
        movable_mask: np.ndarray | None = None,
        mode: Literal["seat", "lift", "reanchor"] = "seat",
    ) -> np.ndarray:
        """Re-anchor and seat/lift using cached projectability and blmin/bond tables."""
        if not self.operator._policy.uses_surface:
            return new_pos
        ref_pos = self.parent_pos if parent_pos is None else parent_pos
        axis = int(self.operator.surface_normal_axis)
        out = _reanchor_positions_to_slab(
            ref_pos, new_pos, self.slab, axis, movable_mask=movable_mask
        )
        if mode == "reanchor" or not (self.test_dist_to_slab and len(self.slab) > 0):
            return out
        if mode == "seat":
            return seat_positions_onto_slab(
                out,
                self.num,
                self.slab,
                self.blmin,
                connectivity_factor=self.cf,
                surface_normal_axis=axis,
                movable_mask=movable_mask,
                top_bond_thresh=self.top_slab_bond_thresh(axis),
                slab_req_matrix=self.slab_req_matrix(),
                is_projectable=self.is_projectable(check_connectivity=False)
                if self.blmin
                else False,
            )
        return self.lift_clear_of_slab(out, movable_mask=movable_mask)

    def assemble_offspring(
        self,
        accepted_mobile: Atoms,
        *,
        center_gas: bool = False,
    ) -> Atoms:
        mutant = self.slab + accepted_mobile
        if center_gas and not self.operator._policy.uses_surface:
            mutant.center()
        if self.check_connectivity:
            mutant.info[_CONNECTIVITY_CHECKED_KEY] = True
        return mutant

    def is_projectable(self, *, check_connectivity: bool = False) -> bool:
        cached = self._projectable_cache.get(check_connectivity)
        if cached is not None:
            return cached
        res = is_blmin_projectable(
            self.num,
            self.blmin,
            slab_numbers=self.slab.get_atomic_numbers()
            if (self.test_dist_to_slab and len(self.slab) > 0)
            else None,
            check_connectivity=check_connectivity,
            connectivity_factor=self.cf,
        )
        self._projectable_cache[check_connectivity] = res
        return res


def _disconnection_gap_arrays(
    positions: np.ndarray,
    bond_thresh: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> float:
    """Array-first shortest gap between the largest component and any other fragment."""
    n = len(positions)
    if n < 2:
        return 0.0
    d_mat = _geom_pairwise_distances(positions, cell=cell, pbc=pbc, use_mic=use_mic)
    adj = d_mat <= bond_thresh
    visited = [False] * n
    groups: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        comp = [start]
        stack = [start]
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]).tolist():
                if not visited[v]:
                    visited[v] = True
                    comp.append(v)
                    stack.append(v)
        groups.append(comp)
    if len(groups) <= 1:
        return 0.0
    groups.sort(key=len, reverse=True)
    largest = groups[0]
    other = [idx for grp in groups[1:] for idx in grp]
    return float(np.min(d_mat[np.ix_(other, largest)]))


def _rescue_best_candidate(
    ctx: _MutationContext,
    failed_candidates: Sequence[tuple[bool, np.ndarray]],
    *,
    movable_mask: np.ndarray | None = None,
    max_steps: int = DEFAULT_RESCUE_MAX_STEPS,
    margin: float = DEFAULT_PROJECTION_MARGIN,
    surface_mode: Literal["seat", "lift", "none"] = "seat",
    try_fast_reconnect: bool = True,
    check_connectivity_proj: bool | None = None,
    already_gathered: bool = False,
) -> Atoms | None:
    """Lazily rank failed trial positions and run one bounded steric/connectivity rescue."""
    if not failed_candidates:
        return None
    parent = ctx.parent_mobile
    parent_pos = parent.get_positions()
    num = parent.get_atomic_numbers()
    cell = parent.get_cell()
    pbc = parent.get_pbc()
    tags = parent.get_tags()
    slab = ctx.slab
    slab_for_score = slab if ctx.test_dist_to_slab else slab[:0]
    eff_cell = cell if ctx.use_mic else None
    eff_pbc = pbc if ctx.use_mic else None

    best_rank: tuple[int, float] | None = None
    best_pos: np.ndarray | None = None
    best_has_clash = True
    bond_thresh = ctx.bond_thresh_matrix() if ctx.check_connectivity else None
    for has_clash, trial_pos in failed_candidates:
        if has_clash and not best_has_clash:
            continue
        steric = (
            _mutation_steric_score(
                trial_pos,
                num,
                slab_for_score,
                ctx.blmin,
                cell=eff_cell,
                pbc=eff_pbc,
            )
            if (has_clash and ctx.blmin)
            else 0.0
        )
        gap = (
            _disconnection_gap_arrays(
                trial_pos,
                bond_thresh,
                cell=cell,
                pbc=pbc,
                use_mic=ctx.use_mic,
            )
            if bond_thresh is not None
            else 0.0
        )
        rank = (1 if has_clash else 0, float(steric + gap))
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_pos = trial_pos
            best_has_clash = bool(has_clash)

    if best_pos is None:
        return None

    axis = int(getattr(ctx.operator, "surface_normal_axis", 2))
    eff_check_conn = (
        ctx.check_connectivity
        if check_connectivity_proj is None
        else bool(check_connectivity_proj)
    )

    def _seat_if_needed(cand_pos: np.ndarray) -> np.ndarray:
        if surface_mode == "seat" and ctx.test_dist_to_slab and len(slab) > 0:
            return seat_positions_onto_slab(
                cand_pos,
                num,
                slab,
                ctx.blmin,
                connectivity_factor=ctx.cf,
                surface_normal_axis=axis,
                movable_mask=movable_mask,
                top_bond_thresh=ctx.top_slab_bond_thresh(axis),
                slab_req_matrix=ctx.slab_req_matrix(),
                is_projectable=ctx.is_projectable(check_connectivity=False)
                if ctx.blmin
                else False,
            )
        return cand_pos

    if try_fast_reconnect and not best_has_clash:
        cand = Atoms(num, positions=best_pos, cell=cell, pbc=pbc, tags=tags)
        reconnected = _reconnect_mobile_components(
            cand,
            use_mic=ctx.use_mic,
            connectivity_factor=ctx.cf,
            movable_mask=movable_mask,
        )
        reconnected.set_positions(
            _seat_if_needed(reconnected.get_positions()), apply_constraint=False
        )
        accepted = ctx.accept_pos(
            reconnected.get_positions(), already_gathered=already_gathered
        )
        if accepted is not None:
            return accepted

    if ctx.blmin and not ctx.is_projectable(check_connectivity=eff_check_conn):
        return None

    repaired_pos = project_steric_and_connectivity(
        best_pos,
        num,
        ctx.blmin,
        cell=cell,
        pbc=pbc,
        tags=tags,
        use_tags=ctx.use_tags,
        split_tag_zero=ctx.split_tag_zero,
        movable_mask=movable_mask,
        slab=slab if (ctx.test_dist_to_slab and len(slab) > 0) else None,
        test_dist_to_slab=ctx.test_dist_to_slab,
        use_mic=ctx.use_mic,
        check_connectivity=eff_check_conn,
        connectivity_factor=ctx.cf,
        surface_normal_axis=axis,
        max_steps=max_steps,
        margin=margin,
        rng=ctx.operator.rng,
    )
    if surface_mode == "seat":
        repaired_pos = _seat_if_needed(repaired_pos)
    elif surface_mode == "lift" and ctx.operator._policy.uses_surface:
        repaired_pos = ctx.apply_surface_placement(
            repaired_pos,
            parent_pos=parent_pos,
            movable_mask=movable_mask,
            mode="lift",
        )
    if not moved_past_identity(parent_pos, repaired_pos, cell=cell, pbc=pbc):
        return None
    return ctx.accept_pos(repaired_pos, already_gathered=already_gathered)


def _try_swap_with_local_relief(
    ctx: _MutationContext,
    pos: np.ndarray,
    num: np.ndarray,
    cell: Any,
    pbc: Any,
    orig_tags: np.ndarray,
    left_indices: np.ndarray | tuple[np.ndarray, ...],
    right_indices: np.ndarray | tuple[np.ndarray, ...],
    *,
    can_local_relax: bool,
    surface_normal_axis: int = 2,
    already_gathered: bool = False,
) -> Atoms | None:
    """Accept a swapped geometry, running one bounded local relief pass on clash."""
    accepted = ctx.accept_pos(pos, already_gathered=already_gathered)
    if accepted is not None:
        return accepted
    if not (
        can_local_relax
        and ctx.mobile_clashes_pos(pos, already_gathered=already_gathered)
    ):
        return None
    swap_mask = np.zeros(len(pos), dtype=bool)
    swap_mask[left_indices] = True
    swap_mask[right_indices] = True
    relaxed_pos = project_steric_and_connectivity(
        pos,
        num,
        ctx.blmin,
        cell=cell,
        pbc=pbc,
        tags=orig_tags,
        use_tags=ctx.use_tags,
        split_tag_zero=ctx.split_tag_zero,
        movable_mask=swap_mask,
        slab=ctx.slab if (ctx.test_dist_to_slab and len(ctx.slab) > 0) else None,
        test_dist_to_slab=ctx.test_dist_to_slab,
        use_mic=ctx.use_mic,
        check_connectivity=False,
        connectivity_factor=ctx.cf,
        surface_normal_axis=surface_normal_axis,
        max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
        rng=ctx.operator.rng,
    )
    return ctx.accept_pos(relaxed_pos, already_gathered=already_gathered)
