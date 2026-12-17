"""Fragment-exchange and subgroup-operator moves for symmetry-aware GA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
)
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    _INFINITE_POINT_GROUPS,
    _group_order_hint,
    contains_required_point_group,
    normalize_point_group,
)
from scgo.symmetry.representatives import (
    _align_matched_reps,
    _match_reps_by_element_and_shell,
    _representative_multiplicities,
    _select_point_group_on_analysis,
    _signed_step,
    _write_core_positions,
    symmetrize_cluster_core,
)
from scgo.system_types.composition import AdsorbateDefinition

_MIN_CORE_RMS = 0.05
_MAX_SUBGROUP_PROBES = 8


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


def _solve_clash_free_linear_step(
    x0: np.ndarray,
    v: np.ndarray,
    zs: Sequence[int],
    *,
    clash_ratio: float,
    min_rms: float = _MIN_CORE_RMS,
    max_t: float = 1.0,
    prefer_max: bool = True,
    rng: Generator | None = None,
) -> float | None:
    """Analytical 1D step ``t in [t_rms, max_t]`` satisfying ``||x0_ij + t v_ij|| >= d_min,ij``."""
    n = len(zs)
    v_rms = float(np.sqrt(np.mean(v * v)))
    if not np.isfinite(v_rms) or v_rms <= 1e-12:
        return None
    t_lo = max(1e-4, float(min_rms) / v_rms)
    t_hi = float(max_t)
    if t_lo > t_hi + 1e-12:
        return None
    if n < 2:
        return min(t_lo, t_hi) if not prefer_max else t_hi

    radii = np.asarray([get_covalent_radius_by_z(int(z)) for z in zs], dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    dx = x0[iu] - x0[ju]
    dv = v[iu] - v[ju]
    d_min_sq = ((radii[iu] + radii[ju]) * float(clash_ratio)) ** 2

    a = np.sum(dv * dv, axis=1)
    b = np.sum(dx * dv, axis=1)
    c = np.sum(dx * dx, axis=1) - d_min_sq

    forbidden: list[tuple[float, float]] = []
    # Stationary pairs (a ~ 0) that already clash forbid all t
    stationary_mask = a <= 1e-14
    if bool(np.any(c[stationary_mask] < -1e-12)):
        return None

    active = np.flatnonzero(~stationary_mask)
    if active.size:
        aa = a[active]
        bb = b[active]
        cc = c[active]
        disc = bb * bb - aa * cc
        hit = disc > 0.0
        if bool(np.any(hit)):
            sqrt_d = np.sqrt(disc[hit])
            aa_h = aa[hit]
            bb_h = bb[hit]
            r1 = (-bb_h - sqrt_d) / aa_h
            r2 = (-bb_h + sqrt_d) / aa_h
            for lo_i, hi_i in zip(np.minimum(r1, r2), np.maximum(r1, r2), strict=True):
                if float(hi_i) > t_lo and float(lo_i) < t_hi:
                    forbidden.append((max(t_lo, float(lo_i)), min(t_hi, float(hi_i))))

    forbidden.sort()
    allowed: list[tuple[float, float]] = []
    cursor = min(t_lo, t_hi)
    for f_lo, f_hi in forbidden:
        if f_lo > cursor + 1e-9:
            allowed.append((cursor, f_lo))
        cursor = max(cursor, f_hi)
    if t_hi >= cursor - 1e-9:
        allowed.append((cursor, max(cursor, t_hi)))

    if not allowed:
        return None
    if prefer_max or rng is None:
        return float(allowed[-1][1])
    seg_lo, seg_hi = allowed[int(rng.integers(len(allowed)))]
    return float(rng.uniform(seg_lo, seg_hi))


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
    """True when the edited core/mobile slice violates covalent blmin."""
    from ase_ga.utilities import atoms_too_close

    from scgo.initialization.atomic_radii import build_blmin_from_zs

    mobile = atoms[start:end]
    if len(mobile) < 2:
        return False
    blmin = build_blmin_from_zs(
        sorted({int(z) for z in mobile.numbers}), ratio=BLMIN_RATIO_DEFAULT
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
    pg = normalize_point_group(point_group)
    if pg is not None:
        try:
            rewritten, _rms, _sym = symmetrize_cluster_core(
                child,
                point_group=pg,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
                rmsd_max=rmsd_max,
                target_point_group=pg,
                update_tags=True,
            )
        except SCGOValidationError:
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
    if pg is not None:
        if not child_geometry_ok(child, start=start, end=end):
            return None
    elif _mobile_region_clashes(child, start=start, end=end):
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
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float | None = DEFAULT_SYMMETRY_RMSD_MAX,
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
        pg_b = _finite_group_label(analysis_b)
        if parent_pg is None or pg_b is None:
            return None
        subs_b = set(_listed_subgroups(analysis_b, exclude=set())) | {pg_b}
        subs_a_proper = _listed_subgroups(analysis_a, exclude={parent_pg})
        shared = [s for s in subs_a_proper if s in subs_b]
        selected_common = False
        if shared and rng.random() < 0.5:
            try:
                chosen = str(rng.choice(shared))
                _select_point_group_on_analysis(analysis_a, chosen)
                _select_point_group_on_analysis(analysis_b, chosen)
                selected_common = True
            except SCGOValidationError:
                return None
        if not selected_common:
            if pg_b == parent_pg:
                pass
            elif parent_pg in subs_b:
                try:
                    _select_point_group_on_analysis(analysis_b, parent_pg)
                except SCGOValidationError:
                    return None
            elif pg_b in set(subs_a_proper):
                try:
                    _select_point_group_on_analysis(analysis_a, pg_b)
                except SCGOValidationError:
                    return None
            elif shared:
                try:
                    chosen = str(rng.choice(shared))
                    _select_point_group_on_analysis(analysis_a, chosen)
                    _select_point_group_on_analysis(analysis_b, chosen)
                except SCGOValidationError:
                    return None
            else:
                return None
        label_a = _finite_group_label(analysis_a)
        label_b = _finite_group_label(analysis_b)
        if label_a is None or label_a != label_b:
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
    mults_a = _representative_multiplicities(analysis_a, frag_a)
    mults_b = _representative_multiplicities(analysis_b, frag_b)
    matched_b = _match_reps_by_element_and_shell(
        pos_a,
        _atomic_numbers_from_atoms(parent_a[start_a:end_a]),
        reps_a,
        pos_b,
        _atomic_numbers_from_atoms(parent_b[start_b:end_b]),
        reps_b,
        mults_a=mults_a,
        mults_b=mults_b,
    )
    if matched_b is None:
        return None

    aligned_b_reps = _align_matched_reps(pos_b, matched_b, pos_a, reps_a)
    diffs = np.linalg.norm(pos_a[reps_a] - aligned_b_reps, axis=1)
    # Exchange one AU site at a time. Primary site is sampled ∝ disagreement;
    # remaining sites follow descending disagreement if the primary is rejected.
    order = [int(i) for i in np.argsort(-diffs)]
    weights = np.asarray(diffs, dtype=np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        return None
    primary = int(rng.choice(len(reps_a), p=weights / total))
    ranked = [primary] + [i for i in order if i != primary]
    zs_a = _atomic_numbers_from_atoms(parent_a[start_a:end_a])
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT
    free_axes_a = list(frag_a.free_axes)
    for site in ranked:
        base_reps = pos_a[reps_a].copy()
        target_site = aligned_b_reps[site].copy()
        unit = _unit_axes(free_axes_a[site] if site < len(free_axes_a) else [])
        if unit:
            target_site = base_reps[site] + _project_onto_axes(
                target_site - base_reps[site], unit
            )
        trial_one = base_reps.copy()
        trial_one[site] = target_site
        try:
            full_one = np.asarray(frag_a.reconstruct(trial_one), dtype=np.float64)
        except RuntimeError:
            continue
        v_mat = full_one - pos_a
        t_star = _solve_clash_free_linear_step(
            pos_a,
            v_mat,
            zs_a,
            clash_ratio=clash_ratio,
            max_t=1.0,
            prefer_max=True,
        )
        if t_star is None:
            continue
        blended = base_reps.copy()
        blended[site] = base_reps[site] + t_star * (target_site - base_reps[site])
        accepted = _reconstruct_accepted(
            parent_a,
            frag_a,
            blended,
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
) -> list[tuple[int, int]]:
    """``(n_axes, site)`` ranked most free first."""
    ranked: list[tuple[int, int]] = []
    for i in range(n_reps):
        axes = free_axes[i] if i < len(free_axes) else []
        ranked.append((len(_unit_axes(axes)), i))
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
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float | None = DEFAULT_SYMMETRY_RMSD_MAX,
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

    def _accept(reps_pos: np.ndarray) -> Atoms | None:
        return _reconstruct_accepted(
            atoms,
            frag,
            reps_pos,
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=start,
            end=end,
            ref_pos=pos,
        )

    # 1) Freest sites: analytical clash-free radial scale or free-axis step.
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT
    for _n_axes, site in _site_freedom(free_axes, len(reps)):
        axes = free_axes[site] if site < len(free_axes) else []
        unit = _unit_axes(axes)
        if not unit:
            continue
        new_reps = pos[reps].copy()
        delta = new_reps[site] - center
        free = _project_onto_axes(delta, unit)
        free_len = float(np.linalg.norm(free))
        if free_len > 1e-12:
            factor = _scale_factor(rng, free_len)
            dir_step = (factor - 1.0) * free
            probe_reps = new_reps.copy()
            probe_reps[site] = new_reps[site] + dir_step
            try:
                v_mat = np.asarray(frag.reconstruct(probe_reps), dtype=np.float64) - pos
                t_star = _solve_clash_free_linear_step(
                    pos, v_mat, zs, clash_ratio=clash_ratio, max_t=1.0, prefer_max=True
                )
            except RuntimeError:
                t_star = None
            if t_star is not None:
                trial_reps = new_reps.copy()
                trial_reps[site] = new_reps[site] + t_star * dir_step
                accepted = _accept(trial_reps)
                if accepted is not None:
                    return accepted

        kick_target = _kick_along_axes(pos[reps[site]], axes, rng, 0.20)
        dir_kick = kick_target - pos[reps[site]]
        if float(np.linalg.norm(dir_kick)) > 1e-12:
            probe_reps = pos[reps].copy()
            probe_reps[site] = kick_target
            try:
                v_mat = np.asarray(frag.reconstruct(probe_reps), dtype=np.float64) - pos
                t_star = _solve_clash_free_linear_step(
                    pos, v_mat, zs, clash_ratio=clash_ratio, max_t=1.0, prefer_max=True
                )
            except RuntimeError:
                t_star = None
            if t_star is not None:
                trial_reps = pos[reps].copy()
                trial_reps[site] = pos[reps[site]] + t_star * dir_kick
                accepted = _accept(trial_reps)
                if accepted is not None:
                    return accepted

    # 2) Swap the farthest same-element, same-orbit-multiplicity representative pair.
    mults = _representative_multiplicities(analysis, frag)
    pairs = [
        (i, j, float(np.linalg.norm(pos[reps[i]] - pos[reps[j]])))
        for i in range(len(reps))
        for j in range(i + 1, len(reps))
        if int(zs[reps[i]]) == int(zs[reps[j]]) and mults[i] == mults[j]
    ]
    if not pairs:
        return None
    i, j, _d = max(pairs, key=lambda t: t[2])
    new_reps = pos[reps].copy()
    new_reps[i], new_reps[j] = new_reps[j].copy(), new_reps[i].copy()
    return _accept(new_reps)


def mutate_core_operators(
    atoms: Atoms,
    rng: Generator,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = DEFAULT_SYMMETRY_TOL,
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
    # Lower-order subgroups unlock more free axes; bound the number of probes.
    candidates.sort(
        key=lambda label: (
            order if (order := _group_order_hint(label)) is not None else 10**6,
            label,
        )
    )
    probed_candidates = candidates[:_MAX_SUBGROUP_PROBES]

    pos = np.asarray(atoms.get_positions()[start:end], dtype=np.float64)
    scored: list[tuple[int, str, Any, list[int], list]] = []
    for chosen in probed_candidates:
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

    zs_sub = _atomic_numbers_from_atoms(atoms[start:end])
    for _score, chosen, frag, movable, free_axes in scored[:2]:
        reps = [int(i) for i in frag.representatives]
        site = max(movable, key=lambda i: len(_unit_axes(free_axes[i])))
        kick_target = _kick_along_axes(
            pos[reps[site]], free_axes[site], rng, float(displace_strength)
        )
        dir_kick = kick_target - pos[reps[site]]
        if float(np.linalg.norm(dir_kick)) <= 1e-12:
            continue
        probe_reps = pos[reps].copy()
        probe_reps[site] = kick_target
        try:
            v_mat = np.asarray(frag.reconstruct(probe_reps), dtype=np.float64) - pos
        except RuntimeError:
            continue
        t_star = _solve_clash_free_linear_step(
            pos,
            v_mat,
            zs_sub,
            clash_ratio=BLMIN_RATIO_DEFAULT,
            min_rms=max(float(tol) * 4.0, 0.02),
            max_t=1.0,
            prefer_max=True,
        )
        if t_star is None:
            continue
        full = pos + t_star * v_mat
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
