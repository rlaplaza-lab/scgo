"""Rattle-style mutations that perturb atomic positions locally."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._slab_clash import unwrap_ga_mobile_pbc
from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _max_clash_free_ray_scale,
    _select_target_group_tags,
    moved_past_identity,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_PROJECTION_MARGIN,
    DEFAULT_RESCUE_MAX_STEPS,
)
from scgo.constants import DEFAULT_REFERENCE_BOND_DIAMETER_A, is_auto_sentinel
from scgo.initialization.atomic_radii import mean_covalent_bond_length_from_zs
from scgo.system_types import SystemType
from scgo.utils.geometry_math import (
    perpendicular_unit,
    random_unit_vector as _random_unit_vector,
)

# Interleaved 16-attempt schedule (full-strength multi-group + half-strength single-group).
_STRENGTH_SCALES = (1.0,) * 4 + (0.5,) * 4 + (1.0,) * 4 + (0.5,) * 4
_KICK_TRIES = 8
_KICK_STRENGTH_REF = 1.6
_KICK_MIN_DISPLACEMENT = 0.8
_HALF_STEP_FLOOR_FRACTION = 0.5
_DEFAULT_RATTLE_BOND_FRAC = 0.30
_DEFAULT_ANISO_IN_PLANE_BOND_FRAC = 0.38
_DEFAULT_ANISO_NORMAL_BOND_FRAC = 0.08

__all__ = ["AnisotropicRattleMutation", "RattleMutation"]


def _ensure_step_length(
    step: np.ndarray, floor: float, *, rng: Any = None
) -> np.ndarray:
    """Stretch a near-zero draw so a half-strength try is a real move."""
    length, minimum = float(np.linalg.norm(step)), float(floor)
    if length >= minimum:
        return step
    if length < _NORM_EPS:
        step = (
            _random_unit_vector(rng) if rng is not None else np.array([1.0, 0.0, 0.0])
        )
        length = 1.0
    return step * (minimum / length)


def _apply_group_step(
    rng: Any,
    positions: np.ndarray,
    indices: np.ndarray,
    step: np.ndarray,
    *,
    break_rigid: bool,
) -> None:
    """Translate ``indices`` by ``step`` (splitting whole-cluster gas moves)."""
    selected = np.asarray(indices, dtype=int)
    if break_rigid and len(selected) == len(positions):
        n_atoms = len(positions)
        if n_atoms < 2:
            return
        selected = rng.choice(
            n_atoms, size=int(rng.integers(1, n_atoms)), replace=False
        )
    positions[selected] += step


def _resolve_rattle_amplitude(
    raw_strength: float | str | None,
    numbers: np.ndarray,
    default_frac: float,
    move_scale: float = 1.0,
) -> float:
    if is_auto_sentinel(raw_strength, include_none=True) or raw_strength is None:
        return default_frac * mean_covalent_bond_length_from_zs(numbers) * move_scale
    return float(raw_strength)


class _RattleBase(MutationOperator):
    """Shared trial, analytical ray-backtracking, and lazy-rescue loop for rattle operators."""

    rattle_prop: float
    move_scale: float

    def _init_rattle(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        *,
        rattle_prop: float,
        move_scale: float,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.rattle_prop = rattle_prop
        self.move_scale = float(move_scale)

    def _run_trials(
        self,
        atoms: Atoms,
        propose_trial: Callable[
            [np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray], bool],
            np.ndarray | None,
        ],
        n_trials: int,
    ) -> Atoms | None:
        slab, parent_mobile, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        self.last_attempt_count = 0
        orig_tags = parent_mobile.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None
        if not self._policy.uses_surface:
            if n_mobile < 2:
                return None
            if self.use_tags and len(unique_tags) == 1:
                only = np.flatnonzero(group_tags == unique_tags[0])
                if len(only) == n_mobile and (
                    int(orig_tags[only[0]]) > 0 or not self.split_core_tag
                ):
                    return None

        already_gathered = False
        if self.use_tags and bool(np.any(parent_mobile.pbc)):
            parent_mobile = parent_mobile.copy()
            parent_mobile.set_constraint()
            unwrap_ga_mobile_pbc(
                parent_mobile, self.system_type, gather_tags=True, unwrap_cluster=False
            )
            already_gathered = True

        pos_ref = parent_mobile.get_positions()
        num = parent_mobile.get_atomic_numbers()
        cell, pbc = parent_mobile.get_cell(), parent_mobile.get_pbc()
        movable_mask = (
            None
            if self.target_tags is None
            else np.isin(orig_tags, list(self.target_tags))
        )
        ctx = _MutationContext.from_operator(self, slab, parent_mobile)
        group_index_map = {
            int(tag): np.flatnonzero(group_tags == tag) for tag in unique_tags
        }
        break_rigid = not self._policy.uses_surface
        is_subset = movable_mask is not None and not bool(np.all(movable_mask))
        can_ray_scale = bool(ctx.blmin) and ctx.is_projectable(check_connectivity=False)
        failed_trials: list[tuple[bool, np.ndarray]] = []

        def _place(cand: np.ndarray) -> np.ndarray:
            if is_subset:
                if (
                    ctx.operator._policy.uses_surface
                    and ctx.test_dist_to_slab
                    and len(slab) > 0
                ):
                    return ctx.lift_clear_of_slab(cand, movable_mask=movable_mask)
                return cand
            if self._policy.slab_is_search_target:
                return cand
            return ctx.apply_surface_placement(
                cand, parent_pos=pos_ref, movable_mask=movable_mask, mode="seat"
            )

        def _finish(cand: np.ndarray) -> Atoms:
            return ctx.assemble_offspring(
                Atoms(num, positions=cand, cell=cell, pbc=pbc, tags=orig_tags),
                center_gas=True,
            )

        for _ in range(n_trials):
            pos = propose_trial(pos_ref, num, unique_tags, group_index_map, break_rigid)
            if pos is None:
                continue
            self.last_attempt_count += 1
            pos = _place(pos)
            if not moved_past_identity(pos_ref, pos, cell=cell, pbc=pbc):
                continue
            has_clash = ctx.mobile_clashes_pos(pos, already_gathered=already_gathered)
            if not has_clash and ctx.preserves_connectivity_pos(pos):
                return _finish(pos)
            if has_clash and can_ray_scale:
                t_star = _max_clash_free_ray_scale(
                    pos_ref,
                    pos - pos_ref,
                    ctx.req_matrix(),
                    skip_mask=ctx.same_moiety_mask() if ctx.use_tags else None,
                    cell=cell,
                    pbc=pbc,
                    use_mic=ctx.use_mic,
                )
                if t_star is not None:
                    scaled = _place(pos_ref + t_star * (pos - pos_ref))
                    if (
                        moved_past_identity(pos_ref, scaled, cell=cell, pbc=pbc)
                        and not ctx.mobile_clashes_pos(
                            scaled, already_gathered=already_gathered
                        )
                        and ctx.preserves_connectivity_pos(scaled)
                    ):
                        return _finish(scaled)
            failed_trials.append((has_clash, pos))

        rescued = _rescue_best_candidate(
            ctx,
            failed_trials,
            movable_mask=movable_mask,
            max_steps=DEFAULT_RESCUE_MAX_STEPS,
            margin=DEFAULT_PROJECTION_MARGIN,
            surface_mode="none" if self._policy.slab_is_search_target else "seat",
            try_fast_reconnect=True,
            already_gathered=already_gathered,
        )
        return (
            None
            if rescued is None
            else ctx.assemble_offspring(rescued, center_gas=True)
        )

    def _run_scaled(
        self,
        atoms: Atoms,
        sample_for_scale: Callable[[np.ndarray, float, bool], Callable[[], np.ndarray]],
    ) -> Atoms | None:
        scale_iter = iter(_STRENGTH_SCALES)

        def _propose(
            pos_ref: np.ndarray,
            num: np.ndarray,
            unique_tags: np.ndarray,
            group_index_map: dict[int, np.ndarray],
            break_rigid: bool,
        ) -> np.ndarray:
            scale = next(scale_iter)
            single = scale < 1.0
            sample_step = sample_for_scale(num, scale, single)
            pos = pos_ref.copy()
            guaranteed = int(self.rng.integers(len(unique_tags)))
            for idx, tag in enumerate(unique_tags):
                if idx != guaranteed and (
                    single or self.rng.random() >= self.rattle_prop
                ):
                    continue
                tag_int = int(tag)
                _apply_group_step(
                    self.rng,
                    pos,
                    group_index_map[tag_int],
                    sample_step(),
                    break_rigid=break_rigid
                    and (not self.use_tags or (self.split_core_tag and tag_int <= 0)),
                )
            return pos

        return self._run_trials(atoms, _propose, len(_STRENGTH_SCALES))


class RattleMutation(_RattleBase):
    """Johnston-style rattle mutation with analytical ray backtracking and rigid-tag support."""

    descriptor = "RattleMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        rattle_strength: float | str = "auto",
        rattle_prop: float = 0.4,
        *,
        move_scale: float = 1.0,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_rattle(
            blmin,
            n_top,
            system_type,
            rattle_prop=rattle_prop,
            move_scale=move_scale,
            **kwargs,
        )
        self.rattle_strength = rattle_strength

    def mutate(self, atoms: Atoms) -> Atoms | None:
        base_strength: float | None = None

        def _make_sampler(
            num: np.ndarray, scale: float, single: bool
        ) -> Callable[[], np.ndarray]:
            nonlocal base_strength
            if base_strength is None:
                base_strength = _resolve_rattle_amplitude(
                    self.rattle_strength,
                    num,
                    _DEFAULT_RATTLE_BOND_FRAC,
                    self.move_scale,
                )
            s = base_strength * scale
            st, floor = 2.0 * s, _HALF_STEP_FLOOR_FRACTION * s
            return lambda: (
                _ensure_step_length(
                    st * (self.rng.random(3) - 0.5), floor, rng=self.rng
                )
                if single
                else st * (self.rng.random(3) - 0.5)
            )

        return self._run_scaled(atoms, _make_sampler)

    def mutate_few_atom_kick(
        self,
        atoms: Atoms,
        *,
        n_atoms: int = 3,
        kick_strength: float | str = "auto",
        max_tries: int = _KICK_TRIES,
        min_displacement: float | str | None = None,
    ) -> Atoms | None:
        """Kick one to a few atoms or tag groups by a large Gaussian step."""
        params: tuple[float, float] | None = None

        def _propose(
            pos_ref: np.ndarray,
            num: np.ndarray,
            unique_tags: np.ndarray,
            group_index_map: dict[int, np.ndarray],
            break_rigid: bool,
        ) -> np.ndarray:
            nonlocal params
            if params is None:
                bscale = (
                    mean_covalent_bond_length_from_zs(num)
                    / DEFAULT_REFERENCE_BOND_DIAMETER_A
                    * self.move_scale
                )
                params = (
                    _KICK_STRENGTH_REF * bscale
                    if is_auto_sentinel(kick_strength, include_none=True)
                    else float(kick_strength),
                    _KICK_MIN_DISPLACEMENT * bscale
                    if is_auto_sentinel(min_displacement, include_none=True)
                    else float(min_displacement),  # type: ignore[arg-type]
                )
            eff_s, floor = params
            chosen = self.rng.choice(
                len(unique_tags),
                size=max(1, min(int(n_atoms), len(unique_tags))),
                replace=False,
            )
            pos = pos_ref.copy()
            for idx in np.atleast_1d(chosen):
                step = _ensure_step_length(
                    self.rng.normal(0.0, eff_s, size=3), floor, rng=self.rng
                )
                tag_int = int(unique_tags[int(idx)])
                _apply_group_step(
                    self.rng,
                    pos,
                    group_index_map[tag_int],
                    step,
                    break_rigid=break_rigid
                    and (not self.use_tags or (self.split_core_tag and tag_int <= 0)),
                )
            return pos

        return self._run_trials(atoms, _propose, max(1, int(max_tries)))


class AnisotropicRattleMutation(_RattleBase):
    """Rattle mutation with stronger in-plane and weaker normal displacement."""

    descriptor = "AnisotropicRattleMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        in_plane_strength: float | str = "auto",
        normal_strength: float | str = "auto",
        rattle_prop: float = 0.5,
        *,
        move_scale: float = 1.0,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_rattle(
            blmin,
            n_top,
            system_type,
            rattle_prop=rattle_prop,
            move_scale=move_scale,
            **kwargs,
        )
        self.in_plane_strength = in_plane_strength
        self.normal_strength = normal_strength

    def mutate(self, atoms: Atoms) -> Atoms | None:
        surface_normal: np.ndarray | None = None
        if self._policy.uses_surface:
            surface_normal = np.zeros(3)
            surface_normal[int(self.surface_normal_axis)] = 1.0
        bases: tuple[float, float] | None = None

        def _make_sampler(
            num: np.ndarray, scale: float, single: bool
        ) -> Callable[[], np.ndarray]:
            nonlocal bases
            if bases is None:
                bases = (
                    _resolve_rattle_amplitude(
                        self.in_plane_strength,
                        num,
                        _DEFAULT_ANISO_IN_PLANE_BOND_FRAC,
                        self.move_scale,
                    ),
                    _resolve_rattle_amplitude(
                        self.normal_strength,
                        num,
                        _DEFAULT_ANISO_NORMAL_BOND_FRAC,
                        self.move_scale,
                    ),
                )
            ip, ns = bases[0] * scale, bases[1] * scale
            normal = (
                surface_normal
                if surface_normal is not None
                else _random_unit_vector(self.rng)
            )
            u = perpendicular_unit(normal)
            v = np.cross(normal, u)
            floor = _HALF_STEP_FLOOR_FRACTION * ip

            def _sample() -> np.ndarray:
                delta = (
                    self.rng.uniform(-ip, ip) * u
                    + self.rng.uniform(-ip, ip) * v
                    + self.rng.uniform(-ns, ns) * normal
                )
                return (
                    _ensure_step_length(delta, floor, rng=self.rng) if single else delta
                )

            return _sample

        return self._run_scaled(atoms, _make_sampler)
