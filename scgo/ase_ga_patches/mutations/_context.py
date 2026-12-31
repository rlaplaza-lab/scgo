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
    gather_positions_by_tag,
    mobile_self_clash_arrays,
    resolve_split_tag_zero,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _connected_components_dense,
    _expand_atomic_tag_zero,
    _get_cached_slab_clash_checker,
    _get_slab_top_layer,
    _reanchor_positions_to_slab,
    _reconnect_positions,
    bond_threshold_for_zs,
    is_blmin_projectable,
    moved_past_identity,
    positions_are_connected,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    _CONNECTIVITY_CHECKED_KEY,
    MutationOperator,
    resolve_op_connectivity_factor,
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
from scgo.initialization.atomic_radii import blmin_matrix
from scgo.system_types.connectivity_factor import (
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.system_types.policy import SystemType
from scgo.utils.geometry_math import pairwise_distances as _geom_pairwise_distances


@dataclass
class _MutationContext:
    """Per-``mutate()`` validation cache avoiding repeated slab/connectivity/Atoms setup."""

    operator: MutationOperator
    slab: Atoms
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
    parent_mobile_template: Atoms | None = None
    _parent_connected: bool | None = None
    _projectable_cache: dict[bool, bool] = field(default_factory=dict)
    _req_matrix_cache: np.ndarray | None = None
    _same_moiety_cache: np.ndarray | None = None
    _bond_thresh_cache: np.ndarray | None = None
    _slab_req_cache: np.ndarray | None = None
    _top_slab_layer_cache: tuple[np.ndarray, list[str], np.ndarray] | None = None
    _top_slab_layer_axis: int | None = None
    _top_slab_bond_cache: np.ndarray | None = None
    _top_slab_bond_axis: int | None = None

    @classmethod
    def from_operator(
        cls,
        operator: MutationOperator,
        slab: Atoms,
        parent_mobile: Atoms,
    ) -> _MutationContext:
        split_zero = resolve_split_tag_zero(
            operator.split_core_tag, operator.system_type, operator.target_tags
        )
        blmin = operator.blmin
        test_slab = bool(operator.test_dist_to_slab)
        tmpl = parent_mobile.copy()
        tmpl.calc = None
        tmpl.set_constraint()
        tmpl.arrays.pop("forces", None)
        return cls(
            operator=operator,
            slab=slab,
            blmin=blmin,
            test_dist_to_slab=test_slab,
            use_tags=bool(operator.use_tags),
            use_mic=bool(operator._policy.uses_surface),
            check_connectivity=not operator.allow_disconnected_mobile,
            cf=normalize_connectivity_factor(resolve_op_connectivity_factor(operator)),
            system_type=operator.system_type,
            split_tag_zero=split_zero,
            slab_checker=(
                _get_cached_slab_clash_checker(slab, blmin)
                if (blmin and test_slab and len(slab) > 0)
                else None
            ),
            num=np.asarray(parent_mobile.get_atomic_numbers(), dtype=int),
            tags=np.asarray(parent_mobile.get_tags(), dtype=int),
            cell=parent_mobile.get_cell(),
            pbc=parent_mobile.get_pbc(),
            parent_pos=parent_mobile.get_positions(),
            parent_mobile_template=tmpl,
        )

    def build_mobile(self, pos: np.ndarray, *, tags: np.ndarray | None = None) -> Atoms:
        """Clone parent mobile template with new positions, preserving per-atom arrays."""
        if self.parent_mobile_template is not None and len(
            self.parent_mobile_template
        ) == len(pos):
            out = self.parent_mobile_template.copy()
            out.set_positions(pos, apply_constraint=False)
            out.set_cell(self.cell, scale_atoms=False)
            out.set_pbc(self.pbc)
            if tags is not None:
                out.set_tags(tags)
            return out
        return Atoms(
            self.num,
            positions=pos,
            cell=self.cell,
            pbc=self.pbc,
            tags=self.tags if tags is None else tags,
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

    def top_slab_layer(
        self, axis: int
    ) -> tuple[np.ndarray, list[str], np.ndarray] | None:
        if len(self.slab) == 0:
            return None
        if self._top_slab_layer_axis == axis:
            return self._top_slab_layer_cache
        self._top_slab_layer_cache = _get_slab_top_layer(self.slab, axis)
        self._top_slab_layer_axis = axis
        return self._top_slab_layer_cache

    def top_slab_bond_thresh(self, axis: int) -> np.ndarray | None:
        if len(self.slab) == 0:
            return None
        if self._top_slab_bond_cache is not None and self._top_slab_bond_axis == axis:
            return self._top_slab_bond_cache
        top_layer_info = self.top_slab_layer(axis)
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
        if len(pos) < 2:
            return True
        return positions_are_connected(
            pos,
            self.bond_thresh_matrix(),
            cell=self.cell,
            pbc=self.pbc,
            use_mic=self.use_mic,
            same_moiety_mask=self.same_moiety_mask() if self.use_tags else None,
        )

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
            check_pos, _ = gather_positions_by_tag(
                pos,
                self.tags,
                self.cell,
                self.pbc,
                skip_tag=0,
            )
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
        return self.build_mobile(pos)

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

    def seat_onto_slab(
        self,
        pos: np.ndarray,
        *,
        movable_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Seat ``pos`` onto the top slab layer while clearing ``blmin``."""
        if not (self.test_dist_to_slab and len(self.slab) > 0):
            return pos
        axis = int(self.operator.surface_normal_axis)
        return seat_positions_onto_slab(
            pos,
            self.num,
            self.slab,
            self.blmin,
            connectivity_factor=self.cf,
            surface_normal_axis=axis,
            movable_mask=movable_mask,
            top_layer_info=self.top_slab_layer(axis),
            top_bond_thresh=self.top_slab_bond_thresh(axis),
            slab_req_matrix=self.slab_req_matrix(),
            is_projectable=self.is_projectable(check_connectivity=False)
            if self.blmin
            else False,
        )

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
            return self.seat_onto_slab(out, movable_mask=movable_mask)
        return self.lift_clear_of_slab(out, movable_mask=movable_mask)

    def project(
        self,
        pos: np.ndarray,
        *,
        movable_mask: np.ndarray | None = None,
        check_connectivity: bool = False,
        max_steps: int = DEFAULT_RESCUE_MAX_STEPS,
        margin: float = DEFAULT_PROJECTION_MARGIN,
    ) -> np.ndarray:
        """Run bounded soft-sphere steric/connectivity projection using cached tables."""
        slab_req = (
            self.slab_req_matrix() if (self.blmin and self.test_dist_to_slab) else None
        )
        req_cross_mov = (
            slab_req[movable_mask]
            if (slab_req is not None and movable_mask is not None)
            else slab_req
        )
        return project_steric_and_connectivity(
            pos,
            self.num,
            self.blmin,
            cell=self.cell,
            pbc=self.pbc,
            tags=self.tags,
            use_tags=self.use_tags,
            split_tag_zero=self.split_tag_zero,
            movable_mask=movable_mask,
            slab=self.slab if (self.test_dist_to_slab and len(self.slab) > 0) else None,
            test_dist_to_slab=self.test_dist_to_slab,
            use_mic=self.use_mic,
            check_connectivity=check_connectivity,
            connectivity_factor=self.cf,
            surface_normal_axis=int(self.operator.surface_normal_axis),
            max_steps=max_steps,
            margin=margin,
            rng=self.operator.rng,
            req_matrix=self.req_matrix() if self.blmin else None,
            req_cross_mov=req_cross_mov,
        )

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

    def try_accept_or_lift(
        self,
        pos: np.ndarray,
        *,
        movable_mask: np.ndarray | None = None,
        can_lift: bool = False,
        already_gathered: bool = False,
    ) -> Atoms | None:
        """Accept ``pos`` if clash-free, or lift off the slab when ``can_lift``."""
        status = self.classify_pos(pos, already_gathered=already_gathered)
        if status == "accepted":
            return self.assemble_offspring(self.build_mobile(pos))
        if status == "slab_clash" and can_lift:
            return self.try_with_slab_lift(
                pos, movable_mask=movable_mask, already_gathered=already_gathered
            )
        return None

    def slab_steric_deficit(self, pos: np.ndarray) -> float:
        """Total positive steric overlap between ``pos`` and ``self.slab``."""
        slab_req = (
            self.slab_req_matrix() if (self.blmin and len(self.slab) > 0) else None
        )
        if slab_req is None or len(pos) == 0:
            return 0.0
        eff_cell, eff_pbc = (self.cell, self.pbc) if self.use_mic else (None, None)
        d_cross = _geom_pairwise_distances(
            pos,
            self.slab.positions,
            cell=eff_cell,
            pbc=eff_pbc,
            use_mic=self.use_mic,
        )
        return float(np.sum(np.maximum(slab_req - d_cross, 0.0)))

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


def _rescue_best_candidate(
    ctx: _MutationContext,
    failed_candidates: Sequence[tuple[bool, np.ndarray]],
    *,
    movable_mask: np.ndarray | None = None,
    max_steps: int = DEFAULT_RESCUE_MAX_STEPS,
    margin: float = DEFAULT_PROJECTION_MARGIN,
    surface_mode: Literal["seat", "lift", "none"] = "seat",
    try_fast_reconnect: bool = True,
    already_gathered: bool = False,
) -> Atoms | None:
    """Lazily rank failed trial positions and run one bounded steric/connectivity rescue."""
    if not failed_candidates:
        return None
    best_rank: tuple[int, float] | None = None
    best_pos: np.ndarray | None = None
    best_has_clash = True
    bond_thresh = ctx.bond_thresh_matrix() if ctx.check_connectivity else None
    same_moiety = ctx.same_moiety_mask() if ctx.use_tags else None
    req_mob = ctx.req_matrix() if ctx.blmin else None
    has_slab_check = bool(ctx.test_dist_to_slab and len(ctx.slab) > 0)
    eff_cell, eff_pbc = (ctx.cell, ctx.pbc) if ctx.use_mic else (None, None)

    for has_clash, trial_pos in failed_candidates:
        if has_clash and not best_has_clash:
            continue
        need_mob_d = len(trial_pos) >= 2 and (
            (has_clash and req_mob is not None) or bond_thresh is not None
        )
        d_mat = (
            _geom_pairwise_distances(
                trial_pos, cell=eff_cell, pbc=eff_pbc, use_mic=ctx.use_mic
            )
            if need_mob_d
            else None
        )
        steric = 0.0
        if has_clash and ctx.blmin:
            if d_mat is not None and req_mob is not None:
                deficit = np.maximum(req_mob - d_mat, 0.0)
                if same_moiety is not None:
                    deficit[same_moiety] = 0.0
                else:
                    np.fill_diagonal(deficit, 0.0)
                steric += 0.5 * float(np.sum(deficit))
            if has_slab_check:
                steric += ctx.slab_steric_deficit(trial_pos)
        gap = 0.0
        if bond_thresh is not None and d_mat is not None:
            adj = d_mat <= bond_thresh
            if same_moiety is not None:
                adj = adj | same_moiety
            n_comp, labels = _connected_components_dense(adj)
            if n_comp > 1:
                largest = labels == int(np.argmax(np.bincount(labels)))
                gap = float(np.min(d_mat[np.ix_(~largest, largest)]))
        rank = (1 if has_clash else 0, float(steric + gap))
        if best_rank is None or rank < best_rank:
            best_rank, best_pos, best_has_clash = rank, trial_pos, bool(has_clash)

    if best_pos is None:
        return None

    def _seat_if_needed(cand_pos: np.ndarray) -> np.ndarray:
        return (
            ctx.seat_onto_slab(cand_pos, movable_mask=movable_mask)
            if surface_mode == "seat"
            else cand_pos
        )

    if try_fast_reconnect and not best_has_clash and len(best_pos) >= 2:
        rec_tags = (
            _expand_atomic_tag_zero(ctx.tags)
            if (ctx.use_tags and ctx.split_tag_zero)
            else ctx.tags
        )
        rec_pos = _seat_if_needed(
            _reconnect_positions(
                best_pos,
                ctx.bond_thresh_matrix(),
                cell=ctx.cell,
                pbc=ctx.pbc,
                use_mic=ctx.use_mic,
                movable_mask=movable_mask,
                tags=rec_tags,
                use_tags=ctx.use_tags,
            )
        )
        accepted = ctx.accept_pos(rec_pos, already_gathered=already_gathered)
        if accepted is not None:
            return accepted

    if ctx.blmin and not ctx.is_projectable(check_connectivity=ctx.check_connectivity):
        return None

    repaired_pos = ctx.project(
        best_pos,
        movable_mask=movable_mask,
        check_connectivity=ctx.check_connectivity,
        max_steps=max_steps,
        margin=margin,
    )
    if surface_mode == "seat":
        repaired_pos = _seat_if_needed(repaired_pos)
    elif (
        surface_mode == "lift"
        and ctx.operator._policy.uses_surface
        and ctx.test_dist_to_slab
        and len(ctx.slab) > 0
    ):
        repaired_pos = ctx.lift_clear_of_slab(repaired_pos, movable_mask=movable_mask)
    if not moved_past_identity(
        ctx.parent_pos, repaired_pos, cell=ctx.cell, pbc=ctx.pbc
    ):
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
    already_gathered: bool = False,
) -> Atoms | None:
    """Accept a swapped geometry, running one bounded local relief pass on clash."""
    if not ctx.mobile_clashes_pos(pos, already_gathered=already_gathered):
        if ctx.preserves_connectivity_pos(pos):
            return ctx.build_mobile(pos, tags=orig_tags)
        return None
    if not can_local_relax:
        return None
    swap_mask = np.zeros(len(pos), dtype=bool)
    swap_mask[left_indices] = True
    swap_mask[right_indices] = True
    relaxed_pos = ctx.project(
        pos,
        movable_mask=swap_mask,
        check_connectivity=False,
        max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
    )
    return ctx.accept_pos(relaxed_pos, already_gathered=already_gathered)
