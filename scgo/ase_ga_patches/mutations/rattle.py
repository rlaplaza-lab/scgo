"""Rattle-style mutations that perturb atomic positions locally."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._slab_clash import unwrap_ga_mobile_pbc
from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _select_target_group_tags,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._operator_base import MutationOperator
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

# Interleaved 16-attempt schedule (8 full-strength + 8 half-strength single-group)
# so crowded surface/adsorbate clusters reach half-strength after 4 misses instead of 8.
_STRENGTH_SCALES = (1.0,) * 4 + (0.5,) * 4 + (1.0,) * 4 + (0.5,) * 4
_KICK_TRIES = 8
_KICK_STRENGTH_REF = 1.6
_KICK_MIN_DISPLACEMENT = 0.8
# Half-strength draws can land near zero. Stretch those to a real step.
_HALF_STEP_FLOOR_FRACTION = 0.5

__all__ = ["AnisotropicRattleMutation", "RattleMutation"]


def _ensure_step_length(
    step: np.ndarray, floor: float, *, rng: Any = None
) -> np.ndarray:
    """Stretch a near-zero draw so a half-strength try is a real move."""
    length = float(np.linalg.norm(step))
    minimum = float(floor)
    if length >= minimum:
        return step
    if length < _NORM_EPS:
        step = (
            _random_unit_vector(rng) if rng is not None else np.array([1.0, 0.0, 0.0])
        )
        length = 1.0
    return step * (minimum / length)


def _tags_to_move(
    rng: Any, unique_tags: np.ndarray, proportion: float, *, single_group: bool
) -> list[Any]:
    """One guaranteed group, plus a fraction of the rest at full strength."""
    guaranteed = int(rng.integers(len(unique_tags)))
    selected = []
    for idx, tag in enumerate(unique_tags):
        if idx == guaranteed or (not single_group and rng.random() < proportion):
            selected.append(tag)
    return selected


def _apply_group_step(
    rng: Any,
    positions: np.ndarray,
    indices: np.ndarray,
    step: np.ndarray,
    *,
    break_rigid: bool,
) -> None:
    """Translate ``indices`` by ``step``.

    On a gas cluster, one step shared by every atom is undone by centering.
    Move a proper subset so the internal distances change.
    """
    selected = np.asarray(indices, dtype=int)
    if break_rigid and len(selected) == len(positions):
        n_atoms = len(positions)
        if n_atoms < 2:
            return
        count = int(rng.integers(1, n_atoms))
        selected = rng.choice(n_atoms, size=count, replace=False)
    positions[selected] += step


def _resolve_rattle_amplitude(
    raw_strength: float | str | None, numbers: np.ndarray, default_frac: float
) -> float:
    """Resolve explicit numeric strength or covalent-bond-scaled ``'auto'`` amplitude."""
    if is_auto_sentinel(raw_strength, include_none=True) or raw_strength is None:
        return default_frac * mean_covalent_bond_length_from_zs(numbers)
    return float(raw_strength)


def _run_rattle_trials(
    operator: MutationOperator,
    atoms: Atoms,
    *,
    propose_trial: Callable[
        [np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray], bool],
        np.ndarray | None,
    ],
    n_trials: int,
    track_attempts: bool = True,
) -> Atoms | None:
    """Shared trial + lazy-rescue loop for rattle and few-atom kick mutations."""
    slab, parent_mobile, n_mobile = split_slab_and_mobile(atoms, operator.n_top)
    orig_tags = parent_mobile.get_tags()
    group_tags, unique_tags = _select_target_group_tags(
        orig_tags,
        use_tags=operator.use_tags,
        target_tags=operator.target_tags,
        split_core_tag=operator.split_core_tag,
    )
    if unique_tags is None:
        return None
    # Centering undoes the only move a one-atom gas cluster can make, and
    # splitting a single rigid tag != 0 moiety would break its internal bonds.
    if not operator._policy.uses_surface:
        if n_mobile < 2:
            if track_attempts:
                operator.last_attempt_count = 0
            return None
        if (
            operator.use_tags
            and operator._policy.has_adsorbate
            and len(unique_tags) == 1
        ):
            only_indices = np.flatnonzero(group_tags == unique_tags[0])
            if len(only_indices) == n_mobile and int(orig_tags[only_indices[0]]) != 0:
                if track_attempts:
                    operator.last_attempt_count = 0
                return None

    has_pbc = bool(np.any(parent_mobile.pbc))
    already_gathered = False
    if operator.use_tags and has_pbc:
        parent_mobile = parent_mobile.copy()
        parent_mobile.set_constraint()
        unwrap_ga_mobile_pbc(
            parent_mobile, operator.system_type, gather_tags=True, unwrap_cluster=False
        )
        already_gathered = True

    pos_ref = parent_mobile.get_positions()
    num = parent_mobile.get_atomic_numbers()
    cell = parent_mobile.get_cell()
    pbc = parent_mobile.get_pbc()
    movable_mask = (
        None
        if operator.target_tags is None
        else np.isin(orig_tags, list(operator.target_tags))
    )
    ctx = _MutationContext.from_operator(operator, slab, parent_mobile)
    group_index_map = {
        int(tag): np.flatnonzero(group_tags == tag) for tag in unique_tags
    }
    break_rigid = not operator._policy.uses_surface
    failed_trials: list[tuple[bool, np.ndarray]] = []
    if track_attempts:
        operator.last_attempt_count = 0

    for _trial_idx in range(n_trials):
        pos = propose_trial(pos_ref, num, unique_tags, group_index_map, break_rigid)
        if pos is None:
            continue
        if track_attempts:
            operator.last_attempt_count += 1
        pos = ctx.apply_surface_placement(
            pos,
            parent_pos=pos_ref,
            movable_mask=movable_mask,
            mode="seat",
        )
        has_clash = ctx.mobile_clashes_pos(pos, already_gathered=already_gathered)
        if not has_clash and ctx.preserves_connectivity_pos(pos):
            top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
            return ctx.assemble_offspring(top, center_gas=True)
        failed_trials.append((has_clash, pos))

    rescued = _rescue_best_candidate(
        ctx,
        failed_trials,
        movable_mask=movable_mask,
        max_steps=DEFAULT_RESCUE_MAX_STEPS,
        margin=DEFAULT_PROJECTION_MARGIN,
        surface_mode="seat",
        try_fast_reconnect=True,
        already_gathered=already_gathered,
    )
    if rescued is None:
        return None
    return ctx.assemble_offspring(rescued, center_gas=True)


def _run_scaled_rattle_trials(
    operator: MutationOperator,
    atoms: Atoms,
    rattle_prop: float,
    sample_for_scale: Callable[[np.ndarray, float, bool], Callable[[], np.ndarray]],
) -> Atoms | None:
    """Shared schedule loop for isotropic and anisotropic rattle."""
    scale_iter = iter(_STRENGTH_SCALES)

    def _propose(
        pos_ref: np.ndarray,
        num: np.ndarray,
        unique_tags: np.ndarray,
        group_index_map: dict[int, np.ndarray],
        break_rigid: bool,
    ) -> np.ndarray:
        scale = next(scale_iter)
        single_group = scale < 1.0
        sample_step = sample_for_scale(num, scale, single_group)
        pos = pos_ref.copy()
        for tag in _tags_to_move(
            operator.rng, unique_tags, rattle_prop, single_group=single_group
        ):
            tag_int = int(tag)
            _apply_group_step(
                operator.rng,
                pos,
                group_index_map[tag_int],
                sample_step(),
                break_rigid=break_rigid
                and (
                    not operator.use_tags
                    or not operator._policy.has_adsorbate
                    or tag_int == 0
                ),
            )
        return pos

    return _run_rattle_trials(
        operator, atoms, propose_trial=_propose, n_trials=len(_STRENGTH_SCALES)
    )


class RattleMutation(MutationOperator):
    descriptor = "RattleMutation"
    """An implementation of the rattle mutation as described in:

    R.L. Johnston Dalton Transactions, Vol. 22,
    No. 22. (2003), pp. 4193-4207

    Parameters
    ----------
    blmin: Dictionary defining the minimum distance between atoms
        after the rattle.

    n_top: Number of atoms optimized by the GA.

    rattle_strength: Strength with which the atoms are moved; each
        Cartesian component is displaced uniformly in
        [-rattle_strength, rattle_strength).

    rattle_prop: The probability with which each atom (or each tag group,
        when use_tags is True) is rattled. One group is always rattled
        per attempt, regardless of this probability.

    test_dist_to_slab: whether to also make sure that the distances
        between the atoms and the slab satisfy the blmin.

    use_tags: if True, the atomic tags will be used to preserve
        molecular identity. Same-tag atoms will then be
        displaced collectively, so that the internal
        geometry is preserved.

    system_type: System type (e.g., "gas_cluster", "surface_cluster",
        "gas_cluster_adsorbate", "surface_cluster_adsorbate").
        Used to ensure physical validity of mutations.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    verbose: bool
        If True, forward verbose diagnostics to ASE (operator verbosity).

    """

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        rattle_strength: float | str = "auto",
        rattle_prop: float = 0.4,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        verbose: bool = False,
        rng: Any = None,
        surface_normal_axis: int = 2,
        move_scale: float = 1.0,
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
        self.rattle_strength = rattle_strength
        self.rattle_prop = rattle_prop
        self.move_scale = float(move_scale)

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Applies the rattle mutation to the given Atoms object."""
        base_strength: float | None = None

        def _make_sampler(
            num: np.ndarray, scale: float, single_group: bool
        ) -> Callable[[], np.ndarray]:
            nonlocal base_strength
            if base_strength is None:
                base_strength = _resolve_rattle_amplitude(
                    self.rattle_strength, num, 0.30
                )
                if is_auto_sentinel(self.rattle_strength, include_none=True):
                    base_strength *= self.move_scale
            strength = base_strength * scale
            st, floor = 2.0 * strength, _HALF_STEP_FLOOR_FRACTION * strength
            return lambda: (
                _ensure_step_length(
                    st * (self.rng.random(3) - 0.5), floor, rng=self.rng
                )
                if single_group
                else st * (self.rng.random(3) - 0.5)
            )

        return _run_scaled_rattle_trials(self, atoms, self.rattle_prop, _make_sampler)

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
        params_cache: list[tuple[float, float]] = []

        def _propose(
            pos_ref: np.ndarray,
            num: np.ndarray,
            unique_tags: np.ndarray,
            group_index_map: dict[int, np.ndarray],
            break_rigid: bool,
        ) -> np.ndarray | None:
            if not params_cache:
                d_cov = mean_covalent_bond_length_from_zs(num)
                bond_scale = d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A
                eff_strength = (
                    _KICK_STRENGTH_REF * bond_scale
                    if is_auto_sentinel(kick_strength, include_none=True)
                    else float(kick_strength)
                )
                eff_floor = (
                    _KICK_MIN_DISPLACEMENT * bond_scale
                    if is_auto_sentinel(min_displacement, include_none=True)
                    else float(min_displacement)  # type: ignore[arg-type]
                )
                params_cache.append((eff_strength, eff_floor))
            eff_strength, floor = params_cache[0]
            kick_count = max(1, min(int(n_atoms), len(unique_tags)))
            chosen = self.rng.choice(len(unique_tags), size=kick_count, replace=False)
            pos = pos_ref.copy()
            for index in np.atleast_1d(chosen):
                step = _ensure_step_length(
                    self.rng.normal(0.0, eff_strength, size=3),
                    floor,
                    rng=self.rng,
                )
                tag_int = int(unique_tags[int(index)])
                _apply_group_step(
                    self.rng,
                    pos,
                    group_index_map[tag_int],
                    step,
                    break_rigid=break_rigid
                    and (
                        not self.use_tags
                        or not self._policy.has_adsorbate
                        or tag_int == 0
                    ),
                )
            return pos

        return _run_rattle_trials(
            self,
            atoms,
            propose_trial=_propose,
            n_trials=max(1, int(max_tries)),
            track_attempts=False,
        )


class AnisotropicRattleMutation(MutationOperator):
    descriptor = "AnisotropicRattleMutation"
    """Rattle mutation with stronger in-plane and weaker normal displacement.

    A random plane is sampled every attempt. Selected atoms (or tag groups) are
    displaced primarily in-plane to encourage exploration of flat/pseudolinear
    regions while still allowing smaller out-of-plane motion.
    """

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        in_plane_strength: float | str = "auto",
        normal_strength: float | str = "auto",
        rattle_prop: float = 0.5,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        surface_normal_axis: int = 2,
        move_scale: float = 1.0,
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
        self.in_plane_strength = in_plane_strength
        self.normal_strength = normal_strength
        self.rattle_prop = rattle_prop
        self.move_scale = float(move_scale)

    def mutate(self, atoms: Atoms) -> Atoms | None:
        surface_normal: np.ndarray | None = None
        if self._policy.uses_surface:
            surface_normal = np.zeros(3)
            surface_normal[int(self.surface_normal_axis)] = 1.0
        bases: tuple[float, float] | None = None

        def _make_sampler(
            num: np.ndarray, scale: float, single_group: bool
        ) -> Callable[[], np.ndarray]:
            nonlocal bases
            if bases is None:
                b_ip = _resolve_rattle_amplitude(self.in_plane_strength, num, 0.38)
                b_n = _resolve_rattle_amplitude(self.normal_strength, num, 0.08)
                if is_auto_sentinel(self.in_plane_strength, include_none=True):
                    b_ip *= self.move_scale
                if is_auto_sentinel(self.normal_strength, include_none=True):
                    b_n *= self.move_scale
                bases = (b_ip, b_n)
            in_plane, normal_s = bases[0] * scale, bases[1] * scale
            normal = (
                surface_normal
                if surface_normal is not None
                else _random_unit_vector(self.rng)
            )
            u = perpendicular_unit(normal)
            v = np.cross(normal, u)
            floor = _HALF_STEP_FLOOR_FRACTION * in_plane

            def _sample() -> np.ndarray:
                delta = (
                    self.rng.uniform(-in_plane, in_plane) * u
                    + self.rng.uniform(-in_plane, in_plane) * v
                    + self.rng.uniform(-normal_s, normal_s) * normal
                )
                return (
                    _ensure_step_length(delta, floor, rng=self.rng)
                    if single_group
                    else delta
                )

            return _sample

        return _run_scaled_rattle_trials(self, atoms, self.rattle_prop, _make_sampler)
