"""Fragment-exchange and subgroup-operator moves for symmetry-aware GA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    cluster_passes_ga_blmin,
    get_covalent_radius_by_z,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
)
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    _select_point_group_on_analysis,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    INFINITE_POINT_GROUPS,
    contains_required_point_group,
    group_order_hint,
    normalize_point_group,
    resolve_active_point_group,
)
from scgo.symmetry.representatives import (
    _align_matched_reps,
    _match_reps_by_element_and_shell,
    _orthonormal_free_basis,
    _representative_multiplicities,
    _representative_orbits,
    _signed_step,
    _world_group_ops_and_center,
    _write_core_positions,
    symmetrize_cluster_core,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.geometry_math import triu_indices_cached

_MIN_CORE_RMS = 0.09
_MAX_SUBGROUP_PROBES = 8


def _finite_group_label(analysis: Any) -> str | None:
    pg = normalize_point_group(str(analysis.point_group))
    if pg is None or pg in INFINITE_POINT_GROUPS or pg == "C1":
        return None
    if int(analysis.order) <= 1:
        return None
    return pg


def _listed_subgroups(analysis: Any, *, exclude: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(exclude) | {"C1"} | set(INFINITE_POINT_GROUPS)
    for raw in analysis.subgroups:
        canon = normalize_point_group(raw) or str(raw)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    return out


def _project_onto_basis(delta: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Orthogonal projection of ``delta`` onto orthonormal row-basis ``basis``."""
    if len(basis) == 0:
        return np.zeros(3, dtype=np.float64)
    return (delta @ basis.T) @ basis


def _kick_along_axes(
    position: np.ndarray,
    axes: Sequence[Sequence[float]],
    rng: Generator,
    strength: float,
) -> np.ndarray:
    out = np.asarray(position, dtype=np.float64).copy()
    for axis in _orthonormal_free_basis(axes):
        out = out + _signed_step(rng, strength) * axis
    return out


def _core_rms(candidate: Atoms, start: int, end: int, ref: np.ndarray) -> float:
    new_pos = np.asarray(candidate.get_positions()[start:end], dtype=np.float64)
    if len(new_pos) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum((new_pos - ref) ** 2, axis=1))))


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
    v_rms = float(np.sqrt(np.mean(np.sum(v * v, axis=1)))) if len(v) > 0 else 0.0
    if not np.isfinite(v_rms) or v_rms <= 1e-12:
        return None
    t_lo = max(1e-4, float(min_rms) / v_rms)
    t_hi = float(max_t)
    if t_lo > t_hi + 1e-12:
        return None
    if n < 2:
        return min(t_lo, t_hi) if not prefer_max else t_hi

    radii = np.asarray([get_covalent_radius_by_z(int(z)) for z in zs], dtype=np.float64)
    iu, ju = triu_indices_cached(n)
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
    end_blocked = False
    for f_lo, f_hi in forbidden:
        if f_hi >= t_hi - 1e-12:
            end_blocked = True
        if f_lo > cursor + 1e-9:
            safe_hi = max(cursor, f_lo - 1e-6)
            if safe_hi >= cursor:
                allowed.append((cursor, safe_hi))
        cursor = max(cursor, f_hi)
    if not end_blocked and t_hi >= cursor - 1e-9:
        allowed.append((cursor, max(cursor, t_hi)))

    if not allowed:
        return None
    if prefer_max or rng is None:
        return float(allowed[-1][1])
    seg_lo, seg_hi = allowed[int(rng.integers(len(allowed)))]
    return float(rng.uniform(seg_lo, seg_hi))


def _solve_reconstructed_rep_step(
    pos: np.ndarray,
    reps: Sequence[int],
    frag: Any,
    site_idx: int,
    target_rep_pos: np.ndarray,
    zs: Sequence[int],
    *,
    clash_ratio: float,
    min_rms: float = _MIN_CORE_RMS,
    max_t: float = 1.0,
    prefer_max: bool = True,
) -> np.ndarray | None:
    """Solve clash-free affine step in full core coordinates toward ``target_rep_pos``."""
    base_reps = pos[list(reps)]
    if float(np.linalg.norm(target_rep_pos - base_reps[site_idx])) <= 1e-12:
        return None
    probe_reps = base_reps.copy()
    probe_reps[site_idx] = target_rep_pos
    try:
        v_mat = np.asarray(frag.reconstruct(probe_reps), dtype=np.float64) - pos
    except RuntimeError:
        return None
    t_star = _solve_clash_free_linear_step(
        pos,
        v_mat,
        zs,
        clash_ratio=clash_ratio,
        min_rms=min_rms,
        max_t=max_t,
        prefer_max=prefer_max,
    )
    if t_star is None:
        return None
    # frag.reconstruct is affine-linear in rep coordinates; avoid a second call.
    full = pos + float(t_star) * v_mat
    if np.allclose(full, pos, atol=1e-6):
        return None
    return full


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
    if end - start < 2:
        return False
    return not cluster_passes_ga_blmin(atoms[start:end], BLMIN_RATIO_DEFAULT)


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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> Atoms | None:
    """Symmetrize when a target is set; otherwise tag the detected group."""
    pg = resolve_active_point_group(point_group)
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
        if not child_geometry_ok(
            child, start=start, end=end, connectivity_factor=connectivity_factor
        ):
            return None
    elif _mobile_region_clashes(child, start=start, end=end):
        return None
    return child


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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> Atoms | None:
    """Swap one high-disagreement AU site from ``parent_b`` into ``parent_a``."""
    pg = resolve_active_point_group(point_group)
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
    zs_a = _atomic_numbers_from_atoms(parent_a[start_a:end_a])
    zs_b = _atomic_numbers_from_atoms(parent_b[start_b:end_b])
    mults_a = _representative_multiplicities(analysis_a, frag_a, tol=tol)
    mults_b = _representative_multiplicities(analysis_b, frag_b, tol=tol)
    matched_b = _match_reps_by_element_and_shell(
        pos_a,
        zs_a,
        reps_a,
        pos_b,
        zs_b,
        reps_b,
        mults_a=mults_a,
        mults_b=mults_b,
    )
    if matched_b is None:
        return None

    ops_a, center_a = _world_group_ops_and_center(analysis_a, pos_a)
    ops_b, center_b = _world_group_ops_and_center(analysis_b, pos_b)
    aligned_b_reps = _align_matched_reps(
        pos_b,
        matched_b,
        pos_a,
        reps_a,
        ops_a=ops_a,
        ops_b=ops_b,
        center_a=center_a,
        center_b=center_b,
        zs_a=zs_a,
        mults_a=mults_a,
        zs_b=zs_b,
    )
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
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT
    free_axes_a = list(frag_a.free_axes)
    for site in ranked:
        basis = _orthonormal_free_basis(
            free_axes_a[site] if site < len(free_axes_a) else []
        )
        if len(basis) == 0:
            continue
        base_site = pos_a[reps_a[site]]
        target_site = base_site + _project_onto_basis(
            aligned_b_reps[site] - base_site, basis
        )
        full_blended = _solve_reconstructed_rep_step(
            pos_a,
            reps_a,
            frag_a,
            site,
            target_site,
            zs_a,
            clash_ratio=clash_ratio,
        )
        if full_blended is None:
            continue
        accepted = _accept_child(
            _write_core_positions(parent_a, start_a, end_a, full_blended),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=start_a,
            end=end_a,
            ref_pos=pos_a,
            connectivity_factor=connectivity_factor,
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
        ranked.append((len(_orthonormal_free_basis(axes)), i))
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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> Atoms | None:
    """Edit the freest AU site (scale, else kick, else homotop orbit swap)."""
    pg = resolve_active_point_group(point_group)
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

    # 1) Freest sites: analytical clash-free radial scale or free-axis step.
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT

    def _try_linear_rep_step(site_idx: int, dir_vec: np.ndarray) -> Atoms | None:
        new_pos_cand = _solve_reconstructed_rep_step(
            pos,
            reps,
            frag,
            site_idx,
            pos[reps[site_idx]] + dir_vec,
            zs,
            clash_ratio=clash_ratio,
        )
        if new_pos_cand is None:
            return None
        return _accept_child(
            _write_core_positions(atoms, start, end, new_pos_cand),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=start,
            end=end,
            ref_pos=pos,
            connectivity_factor=connectivity_factor,
        )

    for _n_axes, site in _site_freedom(free_axes, len(reps)):
        axes = free_axes[site] if site < len(free_axes) else []
        basis = _orthonormal_free_basis(axes)
        if len(basis) == 0:
            continue
        delta = pos[reps[site]] - center
        free = _project_onto_basis(delta, basis)
        free_len = float(np.linalg.norm(free))
        if free_len > 1e-12:
            factor = _scale_factor(rng, free_len)
            accepted = _try_linear_rep_step(site, (factor - 1.0) * free)
            if accepted is not None:
                return accepted

        kick_target = _kick_along_axes(pos[reps[site]], axes, rng, 0.20)
        accepted = _try_linear_rep_step(site, kick_target - pos[reps[site]])
        if accepted is not None:
            return accepted

    # 2) Symmetry-preserving chemical homotop swap: exchange full-orbit
    # coordinates between two different-element orbits of equal multiplicity.
    # Never route swapped coordinates across orthogonal Wyckoff subspaces
    # through ``frag.reconstruct``, which projects orthogonal coords to zero.
    orbits = _representative_orbits(analysis, frag, tol=tol)
    pairs = [
        (i, j, float(np.linalg.norm(pos[reps[i]] - pos[reps[j]])))
        for i in range(len(reps))
        for j in range(i + 1, len(reps))
        if int(zs[reps[i]]) != int(zs[reps[j]])
        and len(orbits[i]) == len(orbits[j])
        and len(orbits[i]) >= 1
        and set(orbits[i]).isdisjoint(orbits[j])
    ]
    if not pairs:
        return None
    pairs.sort(key=lambda t: t[2], reverse=True)
    for i, j, _d in pairs:
        orb_i = orbits[i]
        orb_j = orbits[j]
        swapped_pos = pos.copy()
        swapped_pos[orb_i] = pos[orb_j]
        swapped_pos[orb_j] = pos[orb_i]
        accepted = _accept_child(
            _write_core_positions(atoms, start, end, swapped_pos),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=start,
            end=end,
            ref_pos=pos,
            connectivity_factor=connectivity_factor,
        )
        if accepted is not None:
            return accepted
    return None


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
    if resolve_active_point_group(point_group) is not None:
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
            order if (order := group_order_hint(label)) is not None else 10**6,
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
            i
            for i, axes in enumerate(free_axes[: len(reps)])
            if len(_orthonormal_free_basis(axes)) > 0
        ]
        if reps and movable:
            scored.append((len(movable), chosen, frag, movable, free_axes))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)

    zs_sub = _atomic_numbers_from_atoms(atoms[start:end])
    for _score, chosen, frag, movable, free_axes in scored[:2]:
        reps = [int(i) for i in frag.representatives]
        site = max(
            movable,
            key=lambda i: len(_orthonormal_free_basis(free_axes[i])),
        )
        kick_target = _kick_along_axes(
            pos[reps[site]], free_axes[site], rng, float(displace_strength)
        )
        full = _solve_reconstructed_rep_step(
            pos,
            reps,
            frag,
            site,
            kick_target,
            zs_sub,
            clash_ratio=BLMIN_RATIO_DEFAULT,
            min_rms=max(float(tol) * 4.0, 0.02),
        )
        if full is None:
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
