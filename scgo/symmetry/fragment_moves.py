"""Fragment-exchange and subgroup-operator moves for symmetry-aware GA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import contains_required_point_group, normalize_point_group
from scgo.symmetry.representatives import (
    _INFINITE_POINT_GROUPS,
    _kabsch_align,
    _match_reps_by_element_and_shell,
    _select_point_group_on_analysis,
    _signed_step,
    _write_core_positions,
    symmetrize_cluster_core,
)
from scgo.system_types.composition import AdsorbateDefinition

_MIN_CORE_RMS = 0.05


def _finite_group_label(analysis: Any) -> str | None:
    pg = normalize_point_group(str(getattr(analysis, "point_group", "")))
    if pg is None or pg in _INFINITE_POINT_GROUPS or pg == "C1":
        return None
    if int(getattr(analysis, "order", 0)) <= 1:
        return None
    return pg


def _listed_subgroups(analysis: Any, *, exclude: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(exclude) | {"C1"} | set(_INFINITE_POINT_GROUPS)
    for raw in getattr(analysis, "subgroups", []):
        canon = normalize_point_group(raw) or str(raw)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    return out


def _unit_axes(free_axes: Sequence[Sequence[float]]) -> list[np.ndarray]:
    axes: list[np.ndarray] = []
    for ax in free_axes:
        vec = np.asarray(ax, dtype=np.float64)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            axes.append(vec / nrm)
    return axes


def _project_onto_axes(delta: np.ndarray, axes: Sequence[np.ndarray]) -> np.ndarray:
    free: np.ndarray = np.zeros(3, dtype=np.float64)
    for axis in axes:
        free = free + float(np.dot(delta, axis)) * axis
    return free


def _kick_along_axes(
    position: np.ndarray,
    axes: Sequence[Sequence[float]],
    rng: Generator,
    strength: float,
) -> np.ndarray:
    out = np.asarray(position, dtype=np.float64).copy()
    for axis in _unit_axes(axes):
        out = out + _signed_step(rng, strength) * axis
    return out


def _core_rms(candidate: Atoms, start: int, end: int, ref: np.ndarray) -> float:
    new_pos = np.asarray(candidate.get_positions()[start:end], dtype=np.float64)
    return float(np.sqrt(np.mean((new_pos - ref) ** 2)))


def _analysis_for(
    atoms: Atoms,
    *,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    tol: float,
    point_group: str | None = None,
) -> tuple[Any, int, int] | None:
    try:
        analysis, start, end = molsymm_analysis_for_core(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
        if point_group is not None:
            _select_point_group_on_analysis(analysis, point_group)
    except (RuntimeError, SCGOValidationError):
        return None
    return analysis, start, end


def _mobile_region_clashes(atoms: Atoms, *, start: int, end: int) -> bool:
    """True when the edited core/mobile slice violates covalent blmin (ratio 0.7)."""
    from ase_ga.utilities import (
        atoms_too_close,
        closest_distances_generator,
        get_all_atom_types,
    )

    mobile = atoms[start:end]
    if len(mobile) < 2:
        return False
    blmin = closest_distances_generator(
        get_all_atom_types(mobile, range(len(mobile))),
        ratio_of_covalent_radii=0.7,
    )
    return bool(atoms_too_close(mobile, blmin))


def _accept_child(
    child: Atoms,
    *,
    point_group: str | None,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    tol: float,
    rmsd_max: float | None,
    start: int,
    end: int,
    ref_pos: np.ndarray,
) -> Atoms | None:
    """Symmetrize when a target is set; otherwise tag the detected group."""
    if point_group is not None:
        try:
            rewritten, _rms, sym = symmetrize_cluster_core(
                child,
                point_group=point_group,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
                rmsd_max=rmsd_max,
                target_point_group=point_group,
                update_tags=True,
            )
        except SCGOValidationError:
            return None
        if not contains_required_point_group(
            sym.point_group, point_group, detected_subgroups=sym.subgroups
        ):
            return None
        child = rewritten
    else:
        try:
            sym = analyze_cluster_symmetry(
                child,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
            )
        except SCGOValidationError:
            return None
        apply_symmetry_tags(child, sym, target_point_group=None, broken=False)
    if _core_rms(child, start, end, ref_pos) < _MIN_CORE_RMS:
        return None
    # Exact-target snaps can leave sub-0.1 Å orbit overlaps that local relax
    # clears; unconstrained detected-group moves must stay clash-free up front.
    if point_group is None and _mobile_region_clashes(child, start=start, end=end):
        return None
    return child


def _reconstruct_accepted(
    atoms: Atoms,
    frag: Any,
    new_reps: np.ndarray,
    *,
    point_group: str | None,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    tol: float,
    rmsd_max: float | None,
    start: int,
    end: int,
    ref_pos: np.ndarray,
) -> Atoms | None:
    try:
        full = np.asarray(frag.reconstruct(new_reps), dtype=np.float64)
    except RuntimeError:
        return None
    if np.allclose(full, ref_pos, atol=1e-6):
        return None
    return _accept_child(
        _write_core_positions(atoms, start, end, full),
        point_group=point_group,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        rmsd_max=rmsd_max,
        start=start,
        end=end,
        ref_pos=ref_pos,
    )


def exchange_core_fragments(
    parent_a: Atoms,
    parent_b: Atoms,
    rng: Generator,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    rmsd_max: float | None = 0.05,
) -> Atoms | None:
    """Swap one high-disagreement AU site from ``parent_b`` into ``parent_a``."""
    pg = normalize_point_group(point_group)
    ctx_a = _analysis_for(
        parent_a,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        point_group=pg,
    )
    ctx_b = _analysis_for(
        parent_b,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        point_group=pg,
    )
    if ctx_a is None or ctx_b is None:
        return None
    analysis_a, start_a, end_a = ctx_a
    analysis_b, start_b, end_b = ctx_b

    if pg is None:
        parent_pg = _finite_group_label(analysis_a)
        if parent_pg is None:
            return None
        if rng.random() < 0.5:
            shared = [
                s
                for s in _listed_subgroups(analysis_a, exclude={parent_pg})
                if s in set(_listed_subgroups(analysis_b, exclude={parent_pg}))
            ]
            if shared:
                try:
                    chosen = str(rng.choice(shared))
                    _select_point_group_on_analysis(analysis_a, chosen)
                    _select_point_group_on_analysis(analysis_b, chosen)
                except SCGOValidationError:
                    return None
        if _finite_group_label(analysis_a) is None:
            return None

    try:
        frag_a = analysis_a.fragmentation()
        frag_b = analysis_b.fragmentation()
    except RuntimeError:
        return None

    reps_a = [int(i) for i in frag_a.representatives]
    reps_b = [int(i) for i in frag_b.representatives]
    if len(reps_a) < 2 or len(reps_a) != len(reps_b):
        return None

    pos_a = np.asarray(parent_a.get_positions()[start_a:end_a], dtype=np.float64)
    pos_b = np.asarray(parent_b.get_positions()[start_b:end_b], dtype=np.float64)
    matched_b = _match_reps_by_element_and_shell(
        pos_a,
        _atomic_numbers_from_atoms(parent_a[start_a:end_a]),
        reps_a,
        pos_b,
        _atomic_numbers_from_atoms(parent_b[start_b:end_b]),
        reps_b,
    )
    if matched_b is None:
        return None

    pos_b_aligned = _kabsch_align(pos_b, pos_a)
    diffs = np.linalg.norm(pos_a[reps_a] - pos_b_aligned[matched_b], axis=1)
    # Exchange one AU site at a time. Primary site is sampled ∝ disagreement;
    # remaining sites follow descending disagreement if the primary is rejected.
    order = [int(i) for i in np.argsort(-diffs)]
    weights = np.asarray(diffs, dtype=np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        return None
    primary = int(rng.choice(len(reps_a), p=weights / total))
    ranked = [primary] + [i for i in order if i != primary]
    for site in ranked:
        blended = pos_a[reps_a].copy()
        blended[site] = pos_b_aligned[matched_b[site]]
        try:
            full = np.asarray(frag_a.reconstruct(blended), dtype=np.float64)
        except RuntimeError:
            continue
        if np.allclose(full, pos_a, atol=1e-6):
            continue
        accepted = _accept_child(
            _write_core_positions(parent_a, start_a, end_a, full),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=start_a,
            end=end_a,
            ref_pos=pos_a,
        )
        if accepted is not None:
            return accepted
    return None


def _site_freedom(
    free_axes: Sequence[Sequence[Sequence[float]]], n_reps: int
) -> list[tuple[int, float, int]]:
    """``(n_axes, free_span, site)`` ranked most free first."""
    ranked: list[tuple[int, float, int]] = []
    for i in range(n_reps):
        axes = free_axes[i] if i < len(free_axes) else []
        unit = _unit_axes(axes)
        span = float(sum(float(np.linalg.norm(ax)) for ax in unit))
        ranked.append((len(unit), span, i))
    ranked.sort(reverse=True)
    return ranked


def _scale_factor(rng: Generator, free_len: float) -> float:
    """Relative scale that moves the free component by at least ``_MIN_CORE_RMS``.

    Keep the stretch mild so reconstructed orbits stay above covalent blmin.
    """
    need = _MIN_CORE_RMS / max(free_len, 1e-3)
    delta = float(np.clip(max(need, 0.06), 0.06, 0.15))
    return 1.0 + delta if rng.random() < 0.5 else 1.0 - delta


def mutate_core_fragment(
    atoms: Atoms,
    rng: Generator,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    rmsd_max: float | None = 0.05,
) -> Atoms | None:
    """Edit the freest AU site (scale, else kick, else same-Z swap)."""
    pg = normalize_point_group(point_group)
    ctx = _analysis_for(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        point_group=pg,
    )
    if ctx is None:
        return None
    analysis, start, end = ctx
    if (pg or _finite_group_label(analysis)) is None:
        return None

    try:
        frag = analysis.fragmentation()
    except RuntimeError:
        return None
    reps = [int(i) for i in frag.representatives]
    if not reps:
        return None

    pos = np.asarray(atoms.get_positions()[start:end], dtype=np.float64)
    zs = _atomic_numbers_from_atoms(atoms[start:end])
    free_axes = list(frag.free_axes)
    center = pos.mean(axis=0)
    accept_kw = {
        "point_group": pg,
        "n_slab": n_slab,
        "n_core": n_core,
        "adsorbate_definition": adsorbate_definition,
        "tol": tol,
        "rmsd_max": rmsd_max,
        "start": start,
        "end": end,
        "ref_pos": pos,
    }

    def _take(accepted: Atoms | None) -> Atoms | None:
        if accepted is None:
            return None
        if pg is not None and not child_geometry_ok(accepted, start=start, end=end):
            return None
        return accepted

    # 1) Freest sites: mild scale of free radial component, else kick.
    for _n_axes, _span, site in _site_freedom(free_axes, len(reps)):
        axes = free_axes[site] if site < len(free_axes) else []
        unit = _unit_axes(axes)
        if not unit:
            continue
        new_reps = pos[reps].copy()
        delta = new_reps[site] - center
        free = _project_onto_axes(delta, unit)
        free_len = float(np.linalg.norm(free))
        if free_len > 1e-12:
            for _trial in range(3):
                factor = _scale_factor(rng, free_len)
                trial_reps = new_reps.copy()
                trial_reps[site] = center + (delta - free) + factor * free
                accepted = _take(
                    _reconstruct_accepted(atoms, frag, trial_reps, **accept_kw)
                )
                if accepted is not None:
                    return accepted
        for strength in (0.18, 0.12, 0.08):
            trial_reps = pos[reps].copy()
            trial_reps[site] = _kick_along_axes(trial_reps[site], axes, rng, strength)
            accepted = _take(
                _reconstruct_accepted(atoms, frag, trial_reps, **accept_kw)
            )
            if accepted is not None:
                return accepted

    # 2) Swap the farthest same-element representative pair.
    pairs = [
        (i, j, float(np.linalg.norm(pos[reps[i]] - pos[reps[j]])))
        for i in range(len(reps))
        for j in range(i + 1, len(reps))
        if int(zs[reps[i]]) == int(zs[reps[j]])
    ]
    if not pairs:
        return None
    i, j, _d = max(pairs, key=lambda t: t[2])
    new_reps = pos[reps].copy()
    new_reps[i], new_reps[j] = new_reps[j].copy(), new_reps[i].copy()
    return _take(_reconstruct_accepted(atoms, frag, new_reps, **accept_kw))


def mutate_core_operators(
    atoms: Atoms,
    rng: Generator,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    displace_strength: float = 0.25,
) -> Atoms | None:
    """Drop to the listed subgroup that unlocks the most free axes, then kick."""
    if normalize_point_group(point_group) is not None:
        return None

    ctx = _analysis_for(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
    )
    if ctx is None:
        return None
    analysis, start, end = ctx
    parent_pg = _finite_group_label(analysis)
    if parent_pg is None:
        return None
    candidates = _listed_subgroups(analysis, exclude={parent_pg})
    if not candidates:
        return None

    pos = np.asarray(atoms.get_positions()[start:end], dtype=np.float64)
    scored: list[tuple[int, str, Any, list[int], list]] = []
    for chosen in candidates:
        sub = _analysis_for(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            point_group=chosen,
        )
        if sub is None:
            continue
        sub_analysis, _, _ = sub
        try:
            frag = sub_analysis.fragmentation()
        except RuntimeError:
            continue
        reps = [int(i) for i in frag.representatives]
        free_axes = list(frag.free_axes)
        movable = [
            i for i, axes in enumerate(free_axes[: len(reps)]) if _unit_axes(axes)
        ]
        if reps and movable:
            scored.append((len(movable), chosen, frag, movable, free_axes))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)

    # Prefer the freest subgroup; if the kick fails to leave the parent group,
    # try the next-best subgroup once.
    for _score, chosen, frag, movable, free_axes in scored[:2]:
        reps = [int(i) for i in frag.representatives]
        site = max(movable, key=lambda i: len(_unit_axes(free_axes[i])))
        for strength in (
            float(displace_strength),
            float(displace_strength) * 0.7,
            float(displace_strength) * 0.45,
        ):
            new_reps = pos[reps].copy()
            new_reps[site] = _kick_along_axes(
                new_reps[site], free_axes[site], rng, strength
            )
            try:
                full = np.asarray(frag.reconstruct(new_reps), dtype=np.float64)
            except RuntimeError:
                continue
            child = _write_core_positions(atoms, start, end, full)
            if _mobile_region_clashes(child, start=start, end=end):
                continue
            try:
                sym = analyze_cluster_symmetry(
                    child,
                    n_slab=n_slab,
                    n_core=n_core,
                    adsorbate_definition=adsorbate_definition,
                    tol=tol,
                )
            except SCGOValidationError:
                continue
            detected = normalize_point_group(sym.point_group) or sym.point_group
            if detected == parent_pg:
                continue
            if not contains_required_point_group(
                detected, chosen, detected_subgroups=sym.subgroups
            ):
                continue
            apply_symmetry_tags(child, sym, target_point_group=None, broken=False)
            return child
    return None
