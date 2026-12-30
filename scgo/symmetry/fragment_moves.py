"""Fragment-exchange and subgroup-operator moves for symmetry-aware GA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
)
from scgo.symmetry._frames import (
    kick_along_free_axes,
    orthonormal_free_basis,
    pair_radii_and_sums,
    project_onto_basis,
)
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    _select_point_group_on_analysis,
    analyze_cluster_symmetry,
    try_molsymm_analysis_for_core,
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
    _representative_orbits,
    _write_core_positions,
    align_finite_au_analyses,
    symmetrize_or_tag_core,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    effective_clash_factor,
)

_MIN_CORE_RMS = 0.09
_MAX_SUBGROUP_PROBES = 8


def _finite_group_label(analysis: Any) -> str | None:
    pg = normalize_point_group(str(analysis.point_group))
    if pg is None or pg in INFINITE_POINT_GROUPS or pg == "C1":
        return None
    if int(analysis.order) <= 1:
        return None
    return pg


def _listed_subgroup_pairs(
    analysis: Any, *, exclude: set[str]
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen = set(exclude) | {"C1"} | set(INFINITE_POINT_GROUPS)
    for raw in analysis.subgroups:
        raw_str = str(raw)
        canon = normalize_point_group(raw_str) or raw_str
        if canon in seen:
            continue
        seen.add(canon)
        out.append((canon, raw_str))
    return out


def _listed_subgroups(analysis: Any, *, exclude: set[str]) -> list[str]:
    return [canon for canon, _raw in _listed_subgroup_pairs(analysis, exclude=exclude)]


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
    t_lo = min(t_lo, t_hi)
    if n < 2:
        return t_hi if prefer_max else t_lo

    _radii, iu, ju, r_sum = pair_radii_and_sums(zs)
    dx = x0[iu] - x0[ju]
    dv = v[iu] - v[ju]
    d_min_sq = (r_sum * effective_clash_factor(float(clash_ratio))) ** 2

    from scgo.utils.geometry_math import quadratic_pair_clash_roots

    a, b, c, disc = quadratic_pair_clash_roots(dx, dv, d_min_sq)
    forbidden: list[tuple[float, float]] = []
    # Stationary pairs (a ~ 0) that already clash forbid all t
    stationary_mask = a <= 1e-14
    if bool(np.any(c[stationary_mask] < -1e-12)):
        return None

    hit = (~stationary_mask) & (disc > 0.0)
    if bool(np.any(hit)):
        sqrt_d = np.sqrt(disc[hit])
        aa_h, bb_h = a[hit], b[hit]
        r1 = (-bb_h - sqrt_d) / aa_h
        r2 = (-bb_h + sqrt_d) / aa_h
        for lo_i, hi_i in zip(np.minimum(r1, r2), np.maximum(r1, r2), strict=True):
            if float(hi_i) > t_lo and float(lo_i) < t_hi:
                forbidden.append((max(t_lo, float(lo_i)), min(t_hi, float(hi_i))))

    eps = 1e-6
    forbidden.sort()
    allowed: list[tuple[float, float]] = []
    cursor = t_lo
    for f_lo, f_hi in forbidden:
        safe_hi = min(t_hi, f_lo - eps)
        if safe_hi >= cursor:
            allowed.append((cursor, safe_hi))
        cursor = max(cursor, f_hi + eps)
        if cursor > t_hi:
            break
    if cursor <= t_hi:
        allowed.append((cursor, t_hi))

    if not allowed:
        return None
    return float(allowed[-1][1]) if prefer_max else float(allowed[0][0])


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
    max_t: float | None = 1.0,
) -> np.ndarray | None:
    """Solve clash-free affine step in full core coordinates toward ``target_rep_pos``."""
    base_reps = pos[list(reps)]
    if float(np.linalg.norm(target_rep_pos - base_reps[site_idx])) <= 1e-12:
        return None
    probe_reps = base_reps.copy()
    probe_reps[site_idx] = target_rep_pos
    try:
        pos_sym = np.asarray(frag.reconstruct(base_reps), dtype=np.float64)
        v_mat = np.asarray(frag.reconstruct(probe_reps), dtype=np.float64) - pos_sym
    except RuntimeError:
        return None
    if max_t is None:
        v_rms = (
            float(np.sqrt(np.mean(np.sum(v_mat * v_mat, axis=1))))
            if len(v_mat) > 0
            else 0.0
        )
        eff_max_t = (
            max(1.0, (float(min_rms) / v_rms) * 1.05)
            if np.isfinite(v_rms) and v_rms > 1e-12
            else 1.0
        )
    else:
        eff_max_t = float(max_t)
    t_star = _solve_clash_free_linear_step(
        pos_sym,
        v_mat,
        zs,
        clash_ratio=clash_ratio,
        min_rms=min_rms,
        max_t=eff_max_t,
    )
    if t_star is None:
        return None
    # frag.reconstruct is affine-linear in rep coordinates; anchoring at pos_sym
    # guarantees exact symmetry for any t_star (including t_star < 1).
    full = pos_sym + float(t_star) * v_mat
    if np.allclose(full, pos_sym, atol=1e-6) or np.allclose(full, pos, atol=1e-6):
        return None
    return full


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
    accepted = symmetrize_or_tag_core(
        child,
        point_group=pg,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        rmsd_max=rmsd_max,
    )
    if accepted is None:
        return None
    if _core_rms(accepted, start, end, ref_pos) < _MIN_CORE_RMS:
        return None
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT
    if not child_geometry_ok(
        accepted,
        start=start,
        end=end,
        clash_factor=clash_ratio,
        connectivity_factor=connectivity_factor,
    ):
        return None
    return accepted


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
    ctx_a = try_molsymm_analysis_for_core(
        parent_a,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
        point_group=pg,
    )
    ctx_b = try_molsymm_analysis_for_core(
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
        select_a: str | None = None
        select_b: str | None = None
        if shared and rng.random() < 0.5:
            select_a = select_b = str(rng.choice(shared))
        elif pg_b == parent_pg:
            pass
        elif parent_pg in subs_b:
            select_b = parent_pg
        elif pg_b in set(subs_a_proper):
            select_a = pg_b
        elif shared:
            select_a = select_b = str(rng.choice(shared))
        else:
            return None
        try:
            if select_a is not None:
                _select_point_group_on_analysis(analysis_a, select_a)
            if select_b is not None:
                _select_point_group_on_analysis(analysis_b, select_b)
        except SCGOValidationError:
            return None
        label_a = _finite_group_label(analysis_a)
        label_b = _finite_group_label(analysis_b)
        if label_a is None or label_a != label_b:
            return None

    pair = align_finite_au_analyses(
        parent_a,
        parent_b,
        analysis_a,
        analysis_b,
        start_a=start_a,
        end_a=end_a,
        start_b=start_b,
        end_b=end_b,
        tol=tol,
        min_reps=2,
    )
    if pair is None:
        return None
    diffs = np.linalg.norm(pair.pos_a[pair.reps_a] - pair.aligned_b_reps, axis=1)
    # Exchange one AU site at a time. Primary site is sampled ∝ disagreement;
    # remaining sites follow descending disagreement if the primary is rejected.
    order = [int(i) for i in np.argsort(-diffs)]
    weights = np.asarray(diffs, dtype=np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        return None
    primary = int(rng.choice(len(pair.reps_a), p=weights / total))
    ranked = [primary] + [i for i in order if i != primary]
    clash_ratio = CLASH_HARD_CAP_FACTOR if pg is not None else BLMIN_RATIO_DEFAULT
    free_axes_a = list(pair.frag_a.free_axes)
    for site in ranked:
        basis = orthonormal_free_basis(
            free_axes_a[site] if site < len(free_axes_a) else []
        )
        if len(basis) == 0:
            continue
        base_site = pair.pos_a[pair.reps_a[site]]
        target_site = base_site + project_onto_basis(
            pair.aligned_b_reps[site] - base_site, basis
        )
        full_blended = _solve_reconstructed_rep_step(
            pair.pos_a,
            pair.reps_a,
            pair.frag_a,
            site,
            target_site,
            pair.zs_a,
            clash_ratio=clash_ratio,
        )
        if full_blended is None:
            continue
        child_atoms = _write_core_and_drag_adsorbates(
            parent_a,
            pair.start_a,
            pair.end_a,
            full_blended,
            n_slab=n_slab,
            adsorbate_definition=adsorbate_definition,
        )
        accepted = _accept_child(
            child_atoms,
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            start=pair.start_a,
            end=pair.end_a,
            ref_pos=pair.pos_a,
            connectivity_factor=connectivity_factor,
        )
        if accepted is not None:
            return accepted
    return None


def _write_core_and_drag_adsorbates(
    parent: Atoms,
    start: int,
    end: int,
    new_core_pos: np.ndarray,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
) -> Atoms:
    """Write ``new_core_pos`` into ``parent[start:end]`` and drag attached adsorbates."""
    child_atoms = _write_core_positions(parent, start, end, new_core_pos)
    if adsorbate_definition is not None and end < len(child_atoms):
        from scgo.ase_ga_patches.mutations._geometry import (
            drag_attached_adsorbate_fragments,
        )
        from scgo.utils.geometry_math import in_plane_pbc_mask

        orig_mob = parent.get_positions()[n_slab:]
        new_mob = child_atoms.get_positions()[n_slab:].copy()
        core_mask = np.zeros(len(new_mob), dtype=bool)
        core_mask[: end - n_slab] = True
        use_mic = n_slab > 0 and bool(np.any(child_atoms.pbc))
        eff_pbc = (
            in_plane_pbc_mask(child_atoms.cell, child_atoms.pbc, surface_normal_axis=2)
            if use_mic
            else np.zeros(3, dtype=bool)
        )
        drag_attached_adsorbate_fragments(
            orig_mob,
            new_mob,
            parent.get_tags()[n_slab:],
            core_mask,
            cell=child_atoms.cell if use_mic else None,
            pbc=eff_pbc,
            use_mic=bool(use_mic and np.any(eff_pbc)),
        )
        child_atoms.positions[n_slab:] = new_mob
    return child_atoms


def _site_freedom(
    free_axes: Sequence[Sequence[Sequence[float]]], n_reps: int
) -> list[tuple[int, int]]:
    """``(n_axes, site)`` ranked most free first."""
    ranked: list[tuple[int, int]] = []
    for i in range(n_reps):
        axes = free_axes[i] if i < len(free_axes) else []
        ranked.append((len(orthonormal_free_basis(axes)), i))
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
    ctx = try_molsymm_analysis_for_core(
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
            _write_core_and_drag_adsorbates(
                atoms,
                start,
                end,
                new_pos_cand,
                n_slab=n_slab,
                adsorbate_definition=adsorbate_definition,
            ),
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
        basis = orthonormal_free_basis(axes)
        if len(basis) == 0:
            continue
        delta = pos[reps[site]] - center
        free = project_onto_basis(delta, basis)
        free_len = float(np.linalg.norm(free))
        if free_len > 1e-12:
            factor = _scale_factor(rng, free_len)
            accepted = _try_linear_rep_step(site, (factor - 1.0) * free)
            if accepted is not None:
                return accepted

        kick_target = kick_along_free_axes(pos[reps[site]], axes, rng, 0.20)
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
        # Homotop orbit swap permutes chemical identities across identical 3D
        # core coordinates (the core geometric envelope does not move). Do NOT
        # call _write_core_and_drag_adsorbates here: translating an adsorbate
        # by pos[orb_j] - pos[orb_i] without rotation slams it through the
        # cluster interior or slab, whereas leaving adsorbates on their surface
        # site keeps them outward-facing above the swapped host atom.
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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> Atoms | None:
    """Drop to the listed subgroup that unlocks the most free axes, then kick."""
    if resolve_active_point_group(point_group) is not None:
        return None

    ctx = try_molsymm_analysis_for_core(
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
    candidates = _listed_subgroup_pairs(analysis, exclude={parent_pg})
    if not candidates:
        return None
    # Lower-order subgroups unlock more free axes; bound the number of probes.
    candidates.sort(
        key=lambda item: (
            order if (order := group_order_hint(item[0])) is not None else 10**6,
            item[0],
        )
    )
    probed_candidates = candidates[:_MAX_SUBGROUP_PROBES]

    pos = np.asarray(atoms.get_positions()[start:end], dtype=np.float64)
    # Score candidate subgroups on the existing analysis without re-running
    # molsymm.analyze; only build fragmentation for the top-2 chosen subgroups.
    scored: list[tuple[int, str]] = []
    for canon, raw in probed_candidates:
        try:
            asmbl = analysis.subgroup_assembly(raw)
        except RuntimeError:
            continue
        movable_count = sum(
            1 for axes in asmbl.free_axes if len(orthonormal_free_basis(axes)) > 0
        )
        if movable_count > 0:
            scored.append((movable_count, canon))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)

    zs_sub = _atomic_numbers_from_atoms(atoms[start:end])
    for rank, (_score, chosen) in enumerate(scored[:2]):
        if rank == 0:
            try:
                _select_point_group_on_analysis(analysis, chosen)
                sub_analysis = analysis
            except SCGOValidationError:
                continue
        else:
            sub = try_molsymm_analysis_for_core(
                atoms,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
                point_group=chosen,
            )
            if sub is None:
                continue
            sub_analysis = sub[0]
        try:
            frag = sub_analysis.fragmentation()
        except RuntimeError:
            continue
        reps = [int(i) for i in frag.representatives]
        free_axes = list(frag.free_axes)
        movable = [
            i
            for i, axes in enumerate(free_axes[: len(reps)])
            if len(orthonormal_free_basis(axes)) > 0
        ]
        if not reps or not movable:
            continue
        site = max(
            movable,
            key=lambda i: len(orthonormal_free_basis(free_axes[i])),
        )
        min_rms = max(float(tol) * 4.0, 0.02)
        kick_strength = max(float(displace_strength), min_rms * 1.5)
        kick_target = kick_along_free_axes(
            pos[reps[site]], free_axes[site], rng, kick_strength
        )
        full = _solve_reconstructed_rep_step(
            pos,
            reps,
            frag,
            site,
            kick_target,
            zs_sub,
            clash_ratio=BLMIN_RATIO_DEFAULT,
            min_rms=min_rms,
            max_t=None,
        )
        if full is None:
            continue
        child = _write_core_and_drag_adsorbates(
            atoms,
            start,
            end,
            full,
            n_slab=n_slab,
            adsorbate_definition=adsorbate_definition,
        )
        if not child_geometry_ok(
            child,
            start=start,
            end=end,
            clash_factor=BLMIN_RATIO_DEFAULT,
            connectivity_factor=connectivity_factor,
        ):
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
