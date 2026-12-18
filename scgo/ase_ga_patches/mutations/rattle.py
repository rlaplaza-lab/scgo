"""Rattle-style mutations that perturb atomic positions locally."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations import _common as _mutation_common
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _IDENTITY_ATOL,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _disconnection_gap,
    _mutation_steric_score,
    _random_unit_vector,
    _reanchor_positions_to_slab,
    _reconnect_mobile_components,
    _select_target_group_tags,
    is_blmin_projectable,
    project_steric_and_connectivity,
    seat_positions_onto_slab,
    split_slab_and_mobile,
)
from scgo.constants import DEFAULT_REFERENCE_BOND_DIAMETER_A, is_auto_sentinel
from scgo.initialization.atomic_radii import mean_covalent_bond_length_from_zs
from scgo.initialization.geometry_helpers import _perpendicular_unit
from scgo.system_types import SystemType

# Eight full-strength tries, then eight half-strength single-group tries.
_STRENGTH_SCALES = (1.0,) * 8 + (0.5,) * 8
_KICK_TRIES = 8
_KICK_MIN_DISPLACEMENT = 0.8
# Half-strength draws can land near zero. Stretch those to a real step.
_HALF_STEP_FLOOR_FRACTION = 0.5

__all__ = ["AnisotropicRattleMutation", "RattleMutation"]


def _ensure_step_length(step, floor):
    """Stretch a near-zero draw so a half-strength try is a real move."""
    length = float(np.linalg.norm(step))
    minimum = float(floor)
    if length >= minimum:
        return step
    if length < 1e-12:
        step = np.array([1.0, 0.0, 0.0])
        length = 1.0
    return step * (minimum / length)


def _tags_to_move(rng, unique_tags, proportion, *, single_group):
    """One guaranteed group, plus a fraction of the rest at full strength."""
    guaranteed = int(rng.integers(len(unique_tags)))
    selected = []
    for idx, tag in enumerate(unique_tags):
        if idx == guaranteed or (not single_group and rng.random() < proportion):
            selected.append(tag)
    return selected


def _apply_group_step(rng, positions, indices, step, *, break_rigid):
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
    if is_auto_sentinel(raw_strength, include_none=True):
        return default_frac * mean_covalent_bond_length_from_zs(numbers)
    assert raw_strength is not None
    return float(raw_strength)


def _consider_local_candidate(
    operator: MutationOperator,
    parent: Atoms,
    candidate: Atoms,
    slab: Atoms,
    best: tuple[tuple[int, float], Atoms] | None,
) -> tuple[Atoms | None, tuple[tuple[int, float], Atoms] | None]:
    """Accept a connected move, or keep the trial with smallest steric + disconnection deficit."""
    kwargs = _accept_connected_kwargs(operator, slab)
    has_clash = _mutation_common._mobile_clashes(
        candidate,
        blmin=kwargs["blmin"],
        slab=slab,
        test_dist_to_slab=kwargs["test_dist_to_slab"],
        use_tags=kwargs["use_tags"],
        system_type=kwargs["system_type"],
        split_tag_zero=kwargs["split_tag_zero"],
    )
    if not has_clash and _mutation_common._preserves_mobile_connectivity(
        parent,
        candidate,
        use_mic=kwargs["use_mic"],
        connectivity_factor=kwargs["connectivity_factor"],
    ):
        return candidate, best

    steric = (
        _mutation_steric_score(
            candidate.get_positions(),
            candidate.get_atomic_numbers(),
            slab if kwargs["test_dist_to_slab"] else slab[:0],
            kwargs["blmin"],
            cell=candidate.get_cell() if kwargs["use_mic"] else None,
            pbc=candidate.get_pbc() if kwargs["use_mic"] else None,
        )
        if kwargs["blmin"]
        else 0.0
    )
    gap = _disconnection_gap(
        candidate,
        use_mic=kwargs["use_mic"],
        connectivity_factor=kwargs["connectivity_factor"],
    )
    rank_key = (1 if has_clash else 0, float(steric + gap))
    if best is None or rank_key < best[0]:
        best = (rank_key, candidate.copy())
    return None, best


def _repair_best(
    operator: MutationOperator,
    parent: Atoms,
    slab: Atoms,
    best: tuple[tuple[int, float], Atoms] | None,
) -> Atoms | None:
    if best is None:
        return None
    kwargs = _accept_connected_kwargs(operator, slab)
    cand = best[1]
    movable_mask = (
        None
        if operator.target_tags is None
        else np.isin(cand.get_tags(), list(operator.target_tags))
    )
    # Fast single-step reconnect first when candidate is already clash-free.
    if best[0][0] == 0:
        reconnected = _reconnect_mobile_components(
            cand,
            use_mic=kwargs["use_mic"],
            connectivity_factor=kwargs["connectivity_factor"],
            movable_mask=movable_mask,
        )
        if kwargs["test_dist_to_slab"] and len(slab) > 0:
            reconnected.set_positions(
                seat_positions_onto_slab(
                    reconnected.get_positions(),
                    reconnected.get_atomic_numbers(),
                    slab,
                    kwargs["blmin"],
                    connectivity_factor=kwargs["connectivity_factor"],
                    surface_normal_axis=int(
                        getattr(operator, "surface_normal_axis", 2)
                    ),
                    movable_mask=movable_mask,
                ),
                apply_constraint=False,
            )
        accepted = _accept_connected_candidate(parent, reconnected, **kwargs)
        if accepted is not None:
            return accepted
    blmin = kwargs["blmin"]
    if not is_blmin_projectable(
        cand.get_atomic_numbers(),
        blmin,
        slab_numbers=slab.get_atomic_numbers()
        if kwargs["test_dist_to_slab"] and len(slab) > 0
        else None,
        check_connectivity=True,
        connectivity_factor=kwargs["connectivity_factor"],
    ):
        return None
    repaired_pos = project_steric_and_connectivity(
        cand.get_positions(),
        cand.get_atomic_numbers(),
        blmin,
        cell=cand.get_cell(),
        pbc=cand.get_pbc(),
        tags=cand.get_tags(),
        use_tags=kwargs["use_tags"],
        split_tag_zero=kwargs["split_tag_zero"],
        movable_mask=movable_mask,
        slab=slab if kwargs["test_dist_to_slab"] and len(slab) > 0 else None,
        test_dist_to_slab=kwargs["test_dist_to_slab"],
        use_mic=kwargs["use_mic"],
        check_connectivity=True,
        connectivity_factor=kwargs["connectivity_factor"],
        surface_normal_axis=int(getattr(operator, "surface_normal_axis", 2)),
        max_steps=10,
        margin=0.02,
        rng=operator.rng,
    )
    if kwargs["test_dist_to_slab"] and len(slab) > 0:
        repaired_pos = seat_positions_onto_slab(
            repaired_pos,
            cand.get_atomic_numbers(),
            slab,
            blmin,
            connectivity_factor=kwargs["connectivity_factor"],
            surface_normal_axis=int(getattr(operator, "surface_normal_axis", 2)),
            movable_mask=movable_mask,
        )
    if np.allclose(repaired_pos, parent.get_positions(), rtol=0.0, atol=_IDENTITY_ATOL):
        return None
    repaired = cand.copy()
    repaired.set_constraint()
    repaired.set_positions(repaired_pos, apply_constraint=False)
    return _accept_connected_candidate(parent, repaired, **kwargs)


def _as_offspring(operator, slab, mobile):
    mutant = slab + mobile
    if not operator._policy.uses_surface:
        mutant.center()
    return mutant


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
        self.last_attempt_count = 0

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Applies the rattle mutation to the given Atoms object.

        Args:
            atoms: The Atoms object to be mutated.

        Returns:
            A new Atoms object after applying the rattle mutation, or None if mutation fails.

        """
        slab, atoms, N = split_slab_and_mobile(atoms, self.n_top)
        orig_tags = atoms.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None
        # Centering undoes the only move a one-atom gas cluster can make.
        if not self._policy.uses_surface and N < 2:
            self.last_attempt_count = 0
            return None

        pos_ref = atoms.get_positions()
        num = atoms.get_atomic_numbers()
        cell = atoms.get_cell()
        pbc = atoms.get_pbc()

        parent_mobile = atoms
        self.last_attempt_count = 0
        best: tuple[tuple[int, float], Atoms] | None = None
        break_rigid = not self._policy.uses_surface
        base_strength = _resolve_rattle_amplitude(self.rattle_strength, num, 0.30)
        if is_auto_sentinel(self.rattle_strength, include_none=True):
            base_strength *= float(getattr(self, "_move_scale", 1.0))
        for scale in _STRENGTH_SCALES:
            strength = base_strength * scale
            st = 2.0 * strength
            # Half strength moves one group. A partial rattle disconnects a loose cluster.
            single_group = scale < 1.0
            pos = pos_ref.copy()
            for tag in _tags_to_move(
                self.rng, unique_tags, self.rattle_prop, single_group=single_group
            ):
                delta = st * (self.rng.random(3) - 0.5)
                if single_group:
                    delta = _ensure_step_length(
                        delta, _HALF_STEP_FLOOR_FRACTION * strength
                    )
                _apply_group_step(
                    self.rng,
                    pos,
                    np.flatnonzero(group_tags == tag),
                    delta,
                    break_rigid=break_rigid,
                )

            self.last_attempt_count += 1
            if self._policy.uses_surface:
                pos = _reanchor_positions_to_slab(
                    pos_ref, pos, slab, self.surface_normal_axis
                )
                if self.test_dist_to_slab and len(slab) > 0:
                    mov_m = (
                        None
                        if self.target_tags is None
                        else np.isin(orig_tags, list(self.target_tags))
                    )
                    pos = seat_positions_onto_slab(
                        pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=_mutation_common._resolve_op_connectivity_factor(
                            self
                        ),
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mov_m,
                    )
            top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
            accepted, best = _consider_local_candidate(
                self, parent_mobile, top, slab, best
            )
            if accepted is not None:
                return _as_offspring(self, slab, accepted)

        accepted = _repair_best(self, parent_mobile, slab, best)
        if accepted is None:
            return None
        return _as_offspring(self, slab, accepted)

    def mutate_few_atom_kick(
        self,
        atoms: Atoms,
        *,
        n_atoms: int = 3,
        kick_strength: float = 1.6,
        max_tries: int = _KICK_TRIES,
        min_displacement: float | str | None = None,
    ) -> Atoms | None:
        """Kick one to a few atoms or tag groups by a large Gaussian step."""
        slab, mobile, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        orig_tags = mobile.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None
        if not self._policy.uses_surface and n_mobile < 2:
            return None
        kick_count = max(1, min(int(n_atoms), len(unique_tags)))
        pos_ref = mobile.get_positions()
        num = mobile.get_atomic_numbers()
        cell = mobile.get_cell()
        pbc = mobile.get_pbc()
        if is_auto_sentinel(min_displacement, include_none=True):
            d_cov = mean_covalent_bond_length_from_zs(num)
            floor = _KICK_MIN_DISPLACEMENT * (d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A)
        else:
            assert min_displacement is not None
            floor = float(min_displacement)
        best: tuple[tuple[int, float], Atoms] | None = None
        break_rigid = not self._policy.uses_surface
        for _ in range(max(1, int(max_tries))):
            chosen = self.rng.choice(len(unique_tags), size=kick_count, replace=False)
            pos = pos_ref.copy()
            long_enough = True
            for index in np.atleast_1d(chosen):
                step = self.rng.normal(0.0, float(kick_strength), size=3)
                if float(np.linalg.norm(step)) < floor:
                    long_enough = False
                    break
                _apply_group_step(
                    self.rng,
                    pos,
                    np.flatnonzero(group_tags == unique_tags[int(index)]),
                    step,
                    break_rigid=break_rigid,
                )
            if not long_enough:
                continue
            if self._policy.uses_surface:
                pos = _reanchor_positions_to_slab(
                    pos_ref, pos, slab, self.surface_normal_axis
                )
                if self.test_dist_to_slab and len(slab) > 0:
                    mov_m = (
                        None
                        if self.target_tags is None
                        else np.isin(orig_tags, list(self.target_tags))
                    )
                    pos = seat_positions_onto_slab(
                        pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=_mutation_common._resolve_op_connectivity_factor(
                            self
                        ),
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mov_m,
                    )
            top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
            accepted, best = _consider_local_candidate(self, mobile, top, slab, best)
            if accepted is not None:
                return _as_offspring(self, slab, accepted)
        accepted = _repair_best(self, mobile, slab, best)
        if accepted is None:
            return None
        return _as_offspring(self, slab, accepted)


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
        self.last_attempt_count = 0

    def mutate(self, atoms: Atoms) -> Atoms | None:
        slab, atoms, N = split_slab_and_mobile(atoms, self.n_top)
        orig_tags = atoms.get_tags()
        group_tags, unique_tags = _select_target_group_tags(
            orig_tags,
            use_tags=self.use_tags,
            target_tags=self.target_tags,
            split_core_tag=self.split_core_tag,
        )
        if unique_tags is None:
            return None
        if not self._policy.uses_surface and N < 2:
            self.last_attempt_count = 0
            return None

        pos_ref = atoms.get_positions()
        num = atoms.get_atomic_numbers()
        cell = atoms.get_cell()
        pbc = atoms.get_pbc()

        parent_mobile = atoms
        self.last_attempt_count = 0
        best: tuple[tuple[int, float], Atoms] | None = None
        break_rigid = not self._policy.uses_surface
        base_in_plane = _resolve_rattle_amplitude(self.in_plane_strength, num, 0.38)
        base_normal = _resolve_rattle_amplitude(self.normal_strength, num, 0.08)
        if is_auto_sentinel(self.in_plane_strength, include_none=True):
            base_in_plane *= float(getattr(self, "_move_scale", 1.0))
        if is_auto_sentinel(self.normal_strength, include_none=True):
            base_normal *= float(getattr(self, "_move_scale", 1.0))
        for scale in _STRENGTH_SCALES:
            in_plane = base_in_plane * scale
            normal_s = base_normal * scale
            pos = pos_ref.copy()

            if self._policy.uses_surface:
                normal = np.zeros(3)
                normal[int(self.surface_normal_axis)] = 1.0
            else:
                normal = _random_unit_vector(self.rng)

            u = _perpendicular_unit(normal)
            v = np.cross(normal, u)

            single_group = scale < 1.0
            for tag in _tags_to_move(
                self.rng, unique_tags, self.rattle_prop, single_group=single_group
            ):
                a = self.rng.uniform(-in_plane, in_plane)
                b = self.rng.uniform(-in_plane, in_plane)
                c = self.rng.uniform(-normal_s, normal_s)
                delta = a * u + b * v + c * normal
                if single_group:
                    delta = _ensure_step_length(
                        delta, _HALF_STEP_FLOOR_FRACTION * in_plane
                    )
                _apply_group_step(
                    self.rng,
                    pos,
                    np.flatnonzero(group_tags == tag),
                    delta,
                    break_rigid=break_rigid,
                )

            if self._policy.uses_surface:
                pos = _reanchor_positions_to_slab(
                    pos_ref, pos, slab, self.surface_normal_axis
                )
                if self.test_dist_to_slab and len(slab) > 0:
                    mov_m = (
                        None
                        if self.target_tags is None
                        else np.isin(orig_tags, list(self.target_tags))
                    )
                    pos = seat_positions_onto_slab(
                        pos,
                        num,
                        slab,
                        self.blmin,
                        connectivity_factor=_mutation_common._resolve_op_connectivity_factor(
                            self
                        ),
                        surface_normal_axis=self.surface_normal_axis,
                        movable_mask=mov_m,
                    )
            top = Atoms(num, positions=pos, cell=cell, pbc=pbc, tags=orig_tags)
            self.last_attempt_count += 1
            accepted, best = _consider_local_candidate(
                self, parent_mobile, top, slab, best
            )
            if accepted is not None:
                return _as_offspring(self, slab, accepted)

        accepted = _repair_best(self, parent_mobile, slab, best)
        if accepted is None:
            return None
        return _as_offspring(self, slab, accepted)
