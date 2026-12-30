"""Symmetry-aware seed rescue, Wyckoff growth, coset replication, and combination.

Implements the group-theoretic seed pipeline when ``target_point_group`` is set:

1. **Exact reuse**: keep supergroup/exact matches as-is, snap near-symmetric
   seeds within ``symmetry_rmsd_max``, and discard incompatible geometries.
2. **Single-seed growth**: align a ``G_target``-compatible seed into the Cotton
   frame and grow remaining ``Delta N`` atoms in ``G_target`` Wyckoff orbits.
3. **Coset replication & aligned combination**: rescue small low-symmetry seeds
   (including ``C1`` seeds and relaxed dimers) onto Wyckoff sites whenever
   ``k * counts(S) <= counts(target)`` (jointly packing any remaining orbits),
   and combine multiple seeds only via compatible centered or coset roles.
"""

from __future__ import annotations

import atexit
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

import molsymm
import numpy as np
from ase import Atoms
from ase.data import atomic_numbers as _symbol_to_z
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    get_covalent_radius_by_z,
    mean_covalent_bond_length_from_zs,
    resolve_steric_floor,
    symbols_to_atomic_numbers,
)
from scgo.initialization.candidate_discovery import (
    get_structure_signature,
    is_composition_subset,
)
from scgo.initialization.geometry_helpers import (
    _classify_seed_geometry,
    _clean_seed_atoms,
    _compute_composition_delta,
    _get_positions_hash,
    _remap_rep_indices,
    composition_reorder_indices,
    mark_validation_complete,
    validate_cluster,
)
from scgo.initialization.initialization_config import (
    _MAX_VALID_SEED_COMBINATIONS,
    _SYMMETRY_SEED_SCREEN_LIMIT,
    BLMIN_RATIO_DEFAULT,
    BOND_REPAIR_INSET,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.symmetry._frames import (
    dinfh_inversion_pairs,
    project_orthogonal_to_basis,
    validated_linear_axis,
    verify_positions_invariant_under_ops,
)
from scgo.symmetry.analyze import (
    ClusterSymmetry,
    _atomic_numbers_from_atoms,
    _select_point_group_on_analysis,
    analyze_cluster_symmetry,
    try_analyze_positions,
)
from scgo.symmetry.assembly import (
    _WYCKOFF_MIN_RADIUS_SCALE,
    _cached_site_chamber_info,
    _estimate_wyckoff_plan_count,
    _finalize_symmetric_atoms,
    _get_or_sample_wyckoff_plans,
    _orbit_radius_hint,
    _sample_wyckoff_au_position,
    _wyckoff_pack_sort_key,
    pack_affine_symmetric_basis,
)
from scgo.symmetry.metadata import TAG_POINT_GROUP, apply_symmetry_tags
from scgo.symmetry.policy import (
    INFINITE_POINT_GROUPS,
    allow_linear_supergroup,
    cached_wyckoff_positions,
    contains_required_point_group,
    normalize_point_group,
    require_point_group_label,
)
from scgo.symmetry.representatives import (
    _extract_operation_axes,
    align_operations_to_target,
    symmetrize_cluster_core,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import (
    perpendicular_unit,
    random_rotation_matrix,
    rotation_matrix_a_to_b,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_SITE_WALL_MARGIN_RAD = 0.05
_MAX_SEED_ASSEMBLY_LBFGS_SOLVES = 16
_MAX_SEED_PRODUCT_VISITS = 2000
_ORIGIN_OCCUPANCY_RADIUS_FRAC = 0.30
_COSET_MIN_RADIUS_FRAC = 0.15
_ORBIT_MIN_RADIUS_FRAC = _WYCKOFF_MIN_RADIUS_SCALE
_INVARIANCE_TOL_FLOOR = 1e-2

__all__ = [
    "ScreenedSeedCandidate",
    "SymmetricSeedRole",
    "assemble_symmetric_seeds",
    "combine_seeds_symmetric",
    "filter_template_for_point_group",
    "grow_or_combine_seeds_symmetric",
    "rescue_exact_seed_for_point_group",
    "screen_exact_candidates_for_point_group",
    "screen_sub_candidates_for_point_group",
]


@dataclass(frozen=True)
class SymmetricSeedRole:
    """Role a seed cluster plays inside a ``target_point_group`` assembly."""

    kind: Literal["centered", "coset"]
    site_label: str | None = None
    site_symmetry: str = "C1"
    multiplicity: int = 1
    occupies_origin: bool = False


@dataclass(frozen=True)
class ScreenedSeedCandidate:
    """A pre-screened seed candidate ready for symmetric growth or replication."""

    formula: str
    energy: float
    atoms: Atoms
    role: SymmetricSeedRole


@dataclass(frozen=True)
class _CottonGroupData:
    """Cached Cotton-frame operations, Wyckoff sites, and invariant subspace."""

    point_group: str
    ops: np.ndarray  # (|G|, 3, 3)
    sites: dict[str, Any]
    ordered_sites: tuple[Any, ...]
    inv_basis: np.ndarray  # (d_inv, 3) orthonormal rows
    has_inversion: bool = False


def _origin_occupied(positions: np.ndarray, zs: Sequence[int]) -> bool:
    if len(positions) == 0:
        return False
    min_r = min(get_covalent_radius_by_z(int(z)) for z in zs)
    return bool(
        np.min(np.linalg.norm(positions, axis=1))
        < _ORIGIN_OCCUPANCY_RADIUS_FRAC * min_r
    )


def _centered_pair_allowed(
    is_polar: bool,
    is_centrosymmetric: bool,
    occ1: bool,
    occ2: bool,
    same_seed: bool,
) -> bool:
    """True when two centered seeds can coexist under the target point group.

    Allows distinct concentric centered shells even in centrosymmetric groups
    (e.g. ``Oh Pt6 + Oh Au8``), pruning only dual origin occupancy or
    duplicating the same seed in a centrosymmetric group.
    """
    if is_polar:
        return True
    if occ1 and occ2:
        return False
    return not (is_centrosymmetric and same_seed)


def _same_centered_seed(a: Atoms, b: Atoms) -> bool:
    """True when two centered seeds have identical stoichiometry and geometry."""
    if a is b:
        return True
    if len(a) != len(b) or get_composition_counts(
        a.get_chemical_symbols()
    ) != get_composition_counts(b.get_chemical_symbols()):
        return False
    return get_structure_signature(a) == get_structure_signature(b)


@lru_cache(maxsize=128)
def _cotton_group_data(point_group: str) -> _CottonGroupData:
    """Extract canonical Cotton-frame operations and Wyckoff sites for ``point_group``."""
    pg = require_point_group_label(point_group)
    if pg in INFINITE_POINT_GROUPS or pg == "C1":
        raise SCGOValidationError(
            f"Cotton Wyckoff data requires a non-trivial finite group, got {pg!r}."
        )
    raw_sites = list(cached_wyckoff_positions(pg))
    if not raw_sites:
        raise SCGOValidationError(f"molsymm returned no Wyckoff sites for {pg!r}.")

    gen = max(raw_sites, key=lambda s: (int(s.degrees_of_freedom), int(s.multiplicity)))
    probe_rng = np.random.default_rng(1337)
    ops: np.ndarray | None = None
    for _ in range(32):
        pt = _sample_wyckoff_au_position(gen, 2.5, probe_rng)
        try:
            analysis = molsymm.assemble_from_au(
                pg, [78], np.asfortranarray(pt[None, :], dtype=np.float64), [gen.label]
            )
            _select_point_group_on_analysis(analysis, pg)
            cand_ops = np.asarray(analysis.operations, dtype=np.float64)
            if len(cand_ops) == int(gen.multiplicity):
                ops = cand_ops
                break
        except (RuntimeError, SCGOValidationError):
            continue
    if ops is None:
        raise SCGOValidationError(f"Could not extract Cotton-frame ops for {pg!r}.")

    u, s, _vt = np.linalg.svd(np.mean(ops, axis=0))
    inv_cols = u[:, s > 0.5]
    inv_basis = (
        inv_cols.T.copy() if inv_cols.size else np.zeros((0, 3), dtype=np.float64)
    )
    neg_eye = -np.eye(3, dtype=np.float64)
    has_inv = bool(
        any(np.allclose(op, neg_eye, atol=DEFAULT_SYMMETRY_TOL) for op in ops)
    )
    ops.setflags(write=False)
    inv_basis.setflags(write=False)
    return _CottonGroupData(
        point_group=pg,
        ops=ops,
        sites={str(s.label): s for s in raw_sites},
        ordered_sites=tuple(raw_sites),
        inv_basis=inv_basis,
        has_inversion=has_inv,
    )


atexit.register(_cotton_group_data.cache_clear)


def _orbit_and_cosets_for_direction(
    ops: np.ndarray, unit_dir: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.einsum("nij,j->ni", ops, unit_dir)
    stab_ops = ops[np.linalg.norm(imgs - unit_dir[None, :], axis=1) < 1e-4]
    coset_reps: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    seen: list[np.ndarray] = [unit_dir]
    for idx, img in enumerate(imgs):
        if not any(float(np.linalg.norm(img - prev)) < 1e-4 for prev in seen):
            seen.append(img)
            coset_reps.append(ops[idx])
    return stab_ops, np.stack(coset_reps, axis=0)


def _sample_site_interior_unit(
    gdata: _CottonGroupData, site: Any, rng: Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample a unit direction strictly on ``site`` with exact orbit multiplicity."""
    dof, proj, chamber, c0, mu0 = _cached_site_chamber_info(site)
    mult = int(site.multiplicity)
    if dof == 0:
        return None
    wall_floor = _SITE_WALL_MARGIN_RAD
    if dof >= 2 and chamber.size and c0 is not None and mu0 > 0.0:
        wall_floor = min(_SITE_WALL_MARGIN_RAD, 0.5 * mu0)

    for attempt in range(96):
        if attempt < 48:
            sign = (
                (1 if ((attempt % 2 == 0) ^ (rng.random() < 0.5)) else -1)
                if dof == 1
                else None
            )
            cand = _sample_wyckoff_au_position(site, 1.0, rng, sign=sign)
        else:
            raw = rng.normal(size=3)
            cand = proj @ raw if proj.size else raw
        nrm = float(np.linalg.norm(cand))
        if nrm < 1e-8:
            continue
        unit = cand / nrm
        if dof >= 2 and chamber.size and float((chamber @ unit).min()) < wall_floor:
            continue
        stab_ops, cosets = _orbit_and_cosets_for_direction(gdata.ops, unit)
        if len(cosets) == mult and len(stab_ops) * mult == len(gdata.ops):
            return unit, stab_ops, cosets
    return None


def _align_analysis_to_ops(
    analysis: Any,
    point_group: str,
    target_ops: np.ndarray,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rng: Generator | None = None,
) -> np.ndarray | None:
    try:
        _select_point_group_on_analysis(analysis, point_group)
    except (RuntimeError, SCGOValidationError) as exc:
        logger.debug("Cotton-frame ops alignment failed for %s: %s", point_group, exc)
        return None
    rot = align_operations_to_target(
        np.asarray(analysis.operations, dtype=np.float64),
        target_ops,
        tol=tol,
        rng=rng,
    )
    return (
        None
        if rot is None
        else np.asarray(analysis.frame_xyz, dtype=np.float64) @ rot.T
    )


def _align_atoms_to_ops(
    atoms: Atoms,
    point_group: str,
    target_ops: np.ndarray,
    *,
    tol: float,
    rng: Generator | None = None,
) -> np.ndarray | None:
    zs = _atomic_numbers_from_atoms(atoms)
    analysis = try_analyze_positions(zs, atoms.get_positions(), tol=tol)
    if analysis is None:
        logger.debug("molsymm analysis failed during ops alignment for %s", point_group)
        return None
    return _align_analysis_to_ops(analysis, point_group, target_ops, tol=tol, rng=rng)


def _orient_linear_seed_for_stabilizer(
    seed: Atoms,
    seed_pg: str,
    stab: str,
    stabilizer_ops: np.ndarray,
    *,
    tol: float,
    rng: Generator,
) -> np.ndarray | None:
    zs = _atomic_numbers_from_atoms(seed)
    pos = np.asarray(seed.get_positions(), dtype=np.float64)
    linear = validated_linear_axis(pos, point_group=seed_pg, tol=tol, atomic_numbers=zs)
    if linear is None:
        return None
    com, axis = linear
    rel = pos - com
    proj = rel @ axis
    if seed_pg == "Dinfh":
        pairs = dinfh_inversion_pairs(pos, zs, tol=tol)
        if pairs is None:
            return None
        sym_proj = np.zeros_like(proj)
        for i, j in pairs:
            half = 0.5 * (float(proj[i]) - float(proj[j]))
            sym_proj[i] = half
            sym_proj[j] = -half
        proj = sym_proj
    rel_ideal = proj[:, None] * axis[None, :]
    axes_records = _extract_operation_axes(stabilizer_ops, tol=tol)
    mirrors = [v for d, _, v in axes_records if d < 0]
    propers = [v for d, _, v in axes_records if d > 0]

    dirs: list[np.ndarray] = []
    if stab == "Cs" and mirrors:
        n_hat = mirrors[0]
        raw = rng.normal(size=3)
        in_plane = raw - float(np.dot(raw, n_hat)) * n_hat
        if float(np.linalg.norm(in_plane)) < 1e-8:
            in_plane = perpendicular_unit(n_hat)
        dirs.append(in_plane / max(float(np.linalg.norm(in_plane)), 1e-12))
        if seed_pg == "Dinfh":
            dirs.append(n_hat)
    elif propers:
        c_hat = propers[0]
        dirs.extend([c_hat, -c_hat])
        if seed_pg == "Dinfh" and stab in ("C2", "C2v"):
            if mirrors:
                dirs.extend(mirrors)
            else:
                perp = rng.normal(size=3)
                perp -= float(np.dot(perp, c_hat)) * c_hat
                if float(np.linalg.norm(perp)) > 1e-8:
                    dirs.append(perp / float(np.linalg.norm(perp)))

    for idx in rng.permutation(len(dirs)):
        oriented = rel_ideal @ rotation_matrix_a_to_b(axis, dirs[int(idx)]).T
        if verify_positions_invariant_under_ops(zs, oriented, stabilizer_ops, tol=tol):
            return oriented
    return None


def _analyze_seed_for_group(
    seed: Atoms,
    target_pg: str,
    *,
    tol: float,
    rmsd_max: float,
    allow_snap: bool,
) -> tuple[list[int], Any | None, str | None] | None:
    """Analyze ``seed`` once for ``target_pg`` -> ``(zs, selected_analysis, linear_pg)``."""
    try:
        zs = _atomic_numbers_from_atoms(seed)
    except SCGOValidationError as exc:
        logger.debug("Seed symmetry analysis failed for %s: %s", target_pg, exc)
        return None
    analysis = try_analyze_positions(zs, seed.get_positions(), tol=tol)
    if analysis is None:
        logger.debug("Seed symmetry analysis failed for %s", target_pg)
        return None
    det_pg = normalize_point_group(str(analysis.point_group)) or "C1"
    if allow_snap and det_pg in ("Dinfh", "Cinfv"):
        return zs, None, det_pg
    if allow_snap:
        det_subs = [normalize_point_group(s) or s for s in list(analysis.subgroups)]
        if not contains_required_point_group(
            det_pg,
            target_pg,
            detected_subgroups=det_subs,
            use_known_higher_groups=allow_linear_supergroup(len(zs), target_pg),
        ):
            try:
                work, _rms, _ = symmetrize_cluster_core(
                    seed,
                    point_group=target_pg,
                    tol=tol,
                    rmsd_max=rmsd_max,
                    update_tags=False,
                )
            except (RuntimeError, SCGOValidationError) as exc:
                logger.debug(
                    "Seed symmetrize snap failed for %s (detected %s): %s",
                    target_pg,
                    det_pg,
                    exc,
                )
                return None
            analysis = try_analyze_positions(zs, work.get_positions(), tol=tol)
            if analysis is None:
                return None
    try:
        _select_point_group_on_analysis(analysis, target_pg)
    except (RuntimeError, SCGOValidationError) as exc:
        logger.debug("Point-group selection failed for %s: %s", target_pg, exc)
        return None
    return zs, analysis, None


def _orient_seed_for_stabilizer(
    seed: Atoms,
    site_symmetry: str,
    stabilizer_ops: np.ndarray,
    *,
    tol: float,
    rng: Generator,
    prepared: _PreparedSeedSpec,
) -> np.ndarray | None:
    """Center and orient ``seed`` so its coordinates are invariant under ``stabilizer_ops``."""
    stab = normalize_point_group(site_symmetry) or "C1"
    if prepared.centered_pos is not None:
        return prepared.centered_pos @ random_rotation_matrix(rng).T
    if prepared.linear_pg is not None:
        return _orient_linear_seed_for_stabilizer(
            seed, prepared.linear_pg, stab, stabilizer_ops, tol=tol, rng=rng
        )
    if prepared.ops is None or prepared.frame_xyz is None:
        return None
    rot = align_operations_to_target(prepared.ops, stabilizer_ops, tol=tol, rng=rng)
    orient_xyz = None if rot is None else prepared.frame_xyz @ rot.T
    if orient_xyz is None or not verify_positions_invariant_under_ops(
        prepared.zs,
        orient_xyz,
        stabilizer_ops,
        tol=max(tol * 5.0, _INVARIANCE_TOL_FLOOR),
    ):
        return None
    return orient_xyz


def _snap_and_validate_seed(
    clean: Atoms,
    target_pg: str,
    *,
    tol: float,
    rmsd_max: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> Atoms | None:
    try:
        snapped, _rms, sym2 = symmetrize_cluster_core(
            clean,
            point_group=target_pg,
            tol=tol,
            rmsd_max=float(rmsd_max),
            target_point_group=target_pg,
            update_tags=False,
        )
    except SCGOValidationError as exc:
        logger.debug("Snap-and-validate rejected seed for %s: %s", target_pg, exc)
        return None
    if not contains_required_point_group(
        sym2.point_group,
        target_pg,
        detected_subgroups=sym2.subgroups,
        use_known_higher_groups=allow_linear_supergroup(len(snapped), target_pg),
    ):
        logger.debug(
            "Snapped seed point group %s does not contain target %s",
            sym2.point_group,
            target_pg,
        )
        return None
    _, ok, err = validate_cluster(
        snapped,
        composition=None,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        sort_atoms=False,
        raise_on_failure=False,
    )
    if not ok:
        logger.debug(
            "Snapped seed for %s failed cluster validation: %s", target_pg, err
        )
        return None
    return snapped


def _finalize_validated_symmetric_seed(
    atoms: Atoms,
    composition: list[str],
    point_group: str,
    *,
    cell_side: float,
    tol: float,
    steric_floor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_known_higher_groups: bool | None = None,
    verified_sym: ClusterSymmetry | None = None,
    skip_geometry_check: bool = False,
) -> Atoms | None:
    """Reorder, validate clashes/connectivity, center, verify PG at ``tol``, and stamp tags."""
    symbols = list(composition)
    raw_zs = _atomic_numbers_from_atoms(atoms)
    target_zs = symbols_to_atomic_numbers(symbols)
    try:
        perm = composition_reorder_indices(
            raw_zs,
            target_zs,
            mismatch_msg=f"Cannot map assembled Z={raw_zs} onto target {target_zs}",
        )
    except SCGOValidationError as exc:
        logger.debug("Seed composition reorder failed for %s: %s", point_group, exc)
        return None
    xyz = np.asarray(atoms.get_positions(), dtype=np.float64)[perm]
    sym_in = verified_sym
    if sym_in is not None and not np.array_equal(perm, np.arange(len(perm))):
        sym_in = replace(
            sym_in,
            representative_indices=_remap_rep_indices(
                sym_in.representative_indices, perm
            ),
            atomic_numbers=target_zs,
        )
    try:
        validated = _finalize_symmetric_atoms(
            target_zs,
            symbols,
            xyz,
            point_group,
            cell_side=cell_side,
            tol=tol,
            apply_tags=True,
            clash_factor=steric_floor,
            connectivity_factor=connectivity_factor,
            use_known_higher_groups=use_known_higher_groups,
            verified_sym=sym_in,
            skip_geometry_check=skip_geometry_check,
        )
    except SCGOValidationError as exc:
        logger.debug("Exact-seed finalize rejected %s: %s", point_group, exc)
        return None
    source_db = get_tag(atoms, "scgo_source_db")
    source_run = get_tag(atoms, "scgo_source_run_id")
    if source_db is not None or source_run is not None:
        set_tags(validated, scgo_source_db=source_db, scgo_source_run_id=source_run)
    mark_validation_complete(
        validated,
        steric_floor=steric_floor,
        connectivity_factor=connectivity_factor,
        composition=symbols,
    )
    return validated


def rescue_exact_seed_for_point_group(
    atoms: Atoms,
    target_point_group: str,
    *,
    composition: list[str],
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Keep supergroup/exact matches, snap near-symmetric seeds, discard wrong ones."""
    pg = require_point_group_label(target_point_group)
    clean = _clean_seed_atoms(atoms)
    if len(clean) != len(composition):
        return None
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    use_higher = pg == "C1" or allow_linear_supergroup(len(clean), pg)
    verified_sym: ClusterSymmetry | None = None

    if pg != "C1":
        if (
            pg not in INFINITE_POINT_GROUPS
            and len(clean) >= 3
            and _classify_seed_geometry(clean) not in ("planar", "3d")
        ):
            return None
        try:
            sym = analyze_cluster_symmetry(clean, tol=tol)
        except SCGOValidationError as exc:
            logger.debug("Exact-seed symmetry analysis rejected %s: %s", pg, exc)
            return None
        if contains_required_point_group(
            sym.point_group,
            pg,
            detected_subgroups=sym.subgroups,
            use_known_higher_groups=use_higher,
        ):
            verified_sym = sym
        else:
            try:
                clean, _rms, sym2 = symmetrize_cluster_core(
                    clean,
                    point_group=pg,
                    tol=tol,
                    rmsd_max=float(rmsd_max),
                    target_point_group=pg,
                    update_tags=False,
                )
            except SCGOValidationError as exc:
                logger.debug(
                    "Exact-seed symmetrize rejected %s (detected %s): %s",
                    pg,
                    sym.point_group,
                    exc,
                )
                return None
            if use_higher or contains_required_point_group(
                sym2.point_group,
                pg,
                detected_subgroups=sym2.subgroups,
                use_known_higher_groups=allow_linear_supergroup(len(clean), pg),
            ):
                verified_sym = sym2
            else:
                return None

    validated = _finalize_validated_symmetric_seed(
        clean,
        composition,
        pg,
        cell_side=cell_side,
        tol=tol,
        steric_floor=steric_floor,
        connectivity_factor=connectivity_factor,
        use_known_higher_groups=use_higher,
        verified_sym=verified_sym,
    )
    if validated is None:
        return None
    set_tags(validated, scgo_reused_from_previous_search=True)
    return validated


def _prioritize_candidates_for_screening(
    candidates: list[tuple[float, Atoms]], target_pg: str, limit: int
) -> list[tuple[float, Atoms]]:
    if len(candidates) <= limit:
        return candidates
    return sorted(
        candidates,
        key=lambda item: (
            0
            if normalize_point_group(get_tag(item[1], TAG_POINT_GROUP, None))
            == target_pg
            else 1,
            float(item[0]),
            tuple(item[1].get_chemical_symbols()),
            _get_positions_hash(
                np.ascontiguousarray(
                    np.round(item[1].get_positions(), 6) + 0.0, dtype=np.float64
                )
            ),
        ),
    )[:limit]


def screen_exact_candidates_for_point_group(
    exact_by_formula: dict[str, list[tuple[float, Atoms]]],
    composition: list[str],
    target_point_group: str,
    *,
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    screen_limit: int = _SYMMETRY_SEED_SCREEN_LIMIT,
) -> dict[str, list[tuple[float, Atoms]]]:
    """Filter/rescue exact-match candidates for ``target_point_group``."""
    pg = require_point_group_label(target_point_group)
    screened: dict[str, list[tuple[float, Atoms]]] = {}
    for formula, candidates in sorted(exact_by_formula.items()):
        kept = [
            (energy, rescued)
            for energy, atoms in _prioritize_candidates_for_screening(
                candidates, pg, screen_limit
            )
            if (
                rescued := rescue_exact_seed_for_point_group(
                    atoms,
                    pg,
                    composition=composition,
                    cell_side=cell_side,
                    tol=tol,
                    rmsd_max=rmsd_max,
                    min_distance_factor=min_distance_factor,
                    connectivity_factor=connectivity_factor,
                    blmin_ratio=blmin_ratio,
                )
            )
            is not None
        ]
        if kept:
            screened[formula] = kept
    return screened


def _classify_seed_roles_finite(
    formula: str,
    energy: float,
    atoms: Atoms,
    target_counts: Counter[str],
    gdata: _CottonGroupData,
    *,
    tol: float,
    rmsd_max: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    allow_exact_centered: bool = False,
) -> list[ScreenedSeedCandidate]:
    """Return all valid ``centered`` and ``coset`` roles for one sub-composition seed."""
    if len(atoms) < 2:
        return []
    seed_counts = get_composition_counts(atoms.get_chemical_symbols())
    if not is_composition_subset(seed_counts, target_counts):
        return []

    pg = gdata.point_group
    clean = _clean_seed_atoms(atoms)
    zs = _atomic_numbers_from_atoms(clean)
    analysis = try_analyze_positions(zs, clean.get_positions(), tol=tol)
    if analysis is None:
        logger.debug("Sub-seed symmetry analysis rejected %s for %s", formula, pg)
        return []
    det_pg = normalize_point_group(str(analysis.point_group).strip()) or "C1"
    det_subs = [normalize_point_group(s) or s for s in list(analysis.subgroups)]

    roles_out: list[ScreenedSeedCandidate] = []
    is_linear = det_pg in ("Dinfh", "Cinfv")

    clean_valid_cache: bool | None = None

    def _is_clean_valid() -> bool:
        nonlocal clean_valid_cache
        if clean_valid_cache is None:
            _validated, is_valid, _err = validate_cluster(
                clean,
                composition=None,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                sort_atoms=False,
                raise_on_failure=False,
            )
            clean_valid_cache = bool(is_valid)
        return clean_valid_cache

    # 1) Centered role (k = 1)
    n_seed = sum(seed_counts.values())
    n_target = sum(target_counts.values())
    size_ok = n_seed <= n_target if allow_exact_centered else n_seed < n_target
    if size_ok and _classify_seed_geometry(clean) in ("planar", "3d"):
        already_pg = contains_required_point_group(
            det_pg,
            pg,
            detected_subgroups=det_subs,
            use_known_higher_groups=allow_linear_supergroup(len(clean), pg),
        )
        centered_atoms = (
            (clean if _is_clean_valid() else None)
            if already_pg
            else _snap_and_validate_seed(
                clean,
                pg,
                tol=tol,
                rmsd_max=rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
            )
        )
        if centered_atoms is not None:
            cotton_xyz = (
                _align_analysis_to_ops(analysis, pg, gdata.ops, tol=tol)
                if already_pg
                else _align_atoms_to_ops(centered_atoms, pg, gdata.ops, tol=tol)
            )
            if cotton_xyz is not None:
                roles_out.append(
                    ScreenedSeedCandidate(
                        formula=formula,
                        energy=energy,
                        atoms=centered_atoms,
                        role=SymmetricSeedRole(
                            kind="centered",
                            site_symmetry=pg,
                            multiplicity=1,
                            occupies_origin=_origin_occupied(cotton_xyz, zs),
                        ),
                    )
                )

    # 2) Coset roles (k >= 2) on Wyckoff sites with dof >= 1
    snapped_by_stab: dict[str, Atoms | None] = {}
    for site in gdata.ordered_sites:
        mult = int(site.multiplicity)
        if int(site.degrees_of_freedom) <= 0 or mult < 2:
            continue
        if not is_composition_subset(
            {el: mult * c for el, c in seed_counts.items()}, target_counts
        ):
            continue

        stab = normalize_point_group(str(site.site_symmetry)) or "C1"
        chosen: Atoms | None = None
        if (
            stab == "C1"
            or (
                is_linear
                and contains_required_point_group(
                    det_pg, stab, use_known_higher_groups=True
                )
            )
            or (
                not is_linear
                and contains_required_point_group(
                    det_pg,
                    stab,
                    detected_subgroups=det_subs,
                    use_known_higher_groups=False,
                )
            )
        ):
            chosen = clean if _is_clean_valid() else None
        elif not is_linear:
            if stab not in snapped_by_stab:
                snapped_by_stab[stab] = _snap_and_validate_seed(
                    clean,
                    stab,
                    tol=tol,
                    rmsd_max=rmsd_max,
                    min_distance_factor=min_distance_factor,
                    connectivity_factor=connectivity_factor,
                )
            chosen = snapped_by_stab[stab]

        if chosen is not None:
            roles_out.append(
                ScreenedSeedCandidate(
                    formula=formula,
                    energy=energy,
                    atoms=chosen,
                    role=SymmetricSeedRole(
                        kind="coset",
                        site_label=str(site.label),
                        site_symmetry=stab,
                        multiplicity=mult,
                    ),
                )
            )

    return roles_out


def _has_feasible_wyckoff_completion(
    gdata: _CottonGroupData, delta_symbols: Sequence[str], *, origin_blocked: bool
) -> bool:
    if not delta_symbols:
        return True
    delta_zs = symbols_to_atomic_numbers(delta_symbols)
    sites = (
        [s for s in gdata.ordered_sites if int(s.degrees_of_freedom) != 0]
        if origin_blocked
        else gdata.ordered_sites
    )
    return bool(sites) and _estimate_wyckoff_plan_count(sites, delta_zs) > 0


def screen_sub_candidates_for_point_group(
    sub_by_formula: dict[str, list[tuple[float, Atoms]]],
    target_composition: list[str],
    target_point_group: str,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    screen_limit: int = _SYMMETRY_SEED_SCREEN_LIMIT,
    max_combinations: int = _MAX_VALID_SEED_COMBINATIONS,
) -> tuple[
    dict[tuple[str, SymmetricSeedRole], list[ScreenedSeedCandidate]],
    list[tuple[tuple[str, SymmetricSeedRole], ...]],
]:
    """Screen sub-composition seeds into finite-PG roles and feasible 1-/2-seed plans."""
    pg = require_point_group_label(target_point_group)
    if pg == "C1" or pg in INFINITE_POINT_GROUPS or not sub_by_formula:
        return {}, []

    gdata = _cotton_group_data(pg)
    target_counts = get_composition_counts(target_composition)
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    buckets: dict[tuple[str, SymmetricSeedRole], list[ScreenedSeedCandidate]] = {}

    for formula, candidates in sorted(sub_by_formula.items()):
        for energy, atoms in _prioritize_candidates_for_screening(
            candidates, pg, screen_limit
        ):
            for cand in _classify_seed_roles_finite(
                formula,
                energy,
                atoms,
                target_counts,
                gdata,
                tol=tol,
                rmsd_max=rmsd_max,
                min_distance_factor=steric_floor,
                connectivity_factor=connectivity_factor,
            ):
                buckets.setdefault((formula, cand.role), []).append(cand)

    if not buckets:
        return {}, []
    for cands in buckets.values():
        cands.sort(key=lambda c: c.energy)

    keys = sorted(
        buckets,
        key=lambda k: (
            0 if k[1].kind == "centered" else 1,
            k[1].multiplicity,
            k[0],
            k[1].site_label or "",
            int(k[1].occupies_origin),
        ),
    )
    key_counts = {
        k: Counter(
            {
                el: cnt * k[1].multiplicity
                for el, cnt in get_composition_counts(
                    buckets[k][0].atoms.get_chemical_symbols()
                ).items()
            }
        )
        for k in keys
    }
    key_origin = {k: bool(k[1].occupies_origin) for k in keys}
    is_polar = len(gdata.inv_basis) > 0
    is_centrosymmetric = gdata.has_inversion
    valid_plans: list[tuple[tuple[str, SymmetricSeedRole], ...]] = []

    for k in keys:
        if _has_feasible_wyckoff_completion(
            gdata,
            _compute_composition_delta(key_counts[k], target_counts)[0],
            origin_blocked=key_origin[k],
        ):
            valid_plans.append((k,))
            if len(valid_plans) >= max_combinations:
                break

    for i, k1 in enumerate(keys):
        if len(valid_plans) >= max_combinations:
            break
        for k2 in keys[i:]:
            if (
                k1[1].kind == "centered"
                and k2[1].kind == "centered"
                and not _centered_pair_allowed(
                    is_polar,
                    is_centrosymmetric,
                    key_origin[k1],
                    key_origin[k2],
                    k1 == k2 and len(buckets[k1]) < 2,
                )
            ):
                continue
            c_sum = key_counts[k1] + key_counts[k2]
            if is_composition_subset(
                c_sum, target_counts
            ) and _has_feasible_wyckoff_completion(
                gdata,
                _compute_composition_delta(c_sum, target_counts)[0],
                origin_blocked=key_origin[k1] or key_origin[k2],
            ):
                valid_plans.append((k1, k2))
                if len(valid_plans) >= max_combinations:
                    break

    used = {k for plan in valid_plans for k in plan}
    return {k: buckets[k] for k in used}, valid_plans


_ParamBlock = tuple[int, int, np.ndarray, tuple[float, float], float]


def _append_polar_params(
    params: list[_ParamBlock],
    start: int,
    end: int,
    inv_basis: np.ndarray,
    max_span: float,
    init_vals: Sequence[float],
    proj: np.ndarray | None = None,
) -> None:
    """Add polar-subspace translation parameters along ``inv_basis``."""
    count = end - start
    for d_i, iv in enumerate(inv_basis):
        if proj is not None and float(np.linalg.norm(proj @ iv)) <= 0.5:
            continue
        params.append(
            (
                start,
                end,
                np.broadcast_to(iv, (count, 3)).copy(),
                (-max_span, max_span),
                init_vals[d_i],
            )
        )


def _append_coset_radial_and_polar_params(
    params: list[_ParamBlock],
    start: int,
    end: int,
    unit_dir: np.ndarray,
    cosets: np.ndarray,
    inv_basis: np.ndarray,
    rng: Generator,
    *,
    atoms_per_copy: int,
    min_radius: float,
    max_span: float,
    r_init: float,
    add_polar: bool,
    polar_scale: float,
    proj: np.ndarray | None = None,
) -> bool:
    """Append radial coset basis (if orthogonal component exists) and optional polar params."""
    u_perp = project_orthogonal_to_basis(unit_dir, inv_basis)
    u_nrm = float(np.linalg.norm(u_perp))
    if u_nrm <= 1e-6:
        return False
    u_hat = u_perp / u_nrm
    if atoms_per_copy == 1:
        rad_basis = np.stack([g @ u_hat for g in cosets], axis=0)
    else:
        rad_basis = np.vstack(
            [np.broadcast_to(g @ u_hat, (atoms_per_copy, 3)).copy() for g in cosets]
        )
    params.append((start, end, rad_basis, (min_radius, max_span), r_init))
    if add_polar and len(inv_basis) > 0:
        inits = [
            float(rng.uniform(-polar_scale, polar_scale)) for _ in range(len(inv_basis))
        ]
        _append_polar_params(params, start, end, inv_basis, max_span, inits, proj)
    return True


@dataclass(frozen=True)
class _PreparedSeedSpec:
    """Pre-analyzed immutable seed block reused across assembly trials."""

    seed: Atoms
    role: SymmetricSeedRole
    symbols: list[str]
    zs: list[int]
    ops: np.ndarray | None = None
    frame_xyz: np.ndarray | None = None
    linear_pg: str | None = None
    centered_pos: np.ndarray | None = None


def _prepare_seed_specs(
    seed_specs: Sequence[tuple[Atoms, SymmetricSeedRole]],
    pg: str,
    *,
    tol: float,
    rmsd_max: float,
) -> list[_PreparedSeedSpec] | None:
    """Analyze/snap each immutable seed once before the multi-trial assembly loop."""
    prepared: list[_PreparedSeedSpec] = []
    for seed, role in seed_specs:
        syms = seed.get_chemical_symbols()
        stab = normalize_point_group(role.site_symmetry) or "C1"
        if role.kind == "coset" and stab == "C1":
            try:
                zs = _atomic_numbers_from_atoms(seed)
            except SCGOValidationError as exc:
                logger.debug("Symmetric seed combination prep rejected: %s", exc)
                return None
            pos = np.asarray(seed.get_positions(), dtype=np.float64)
            prepared.append(
                _PreparedSeedSpec(
                    seed=seed,
                    role=role,
                    symbols=syms,
                    zs=zs,
                    centered_pos=pos - np.mean(pos, axis=0),
                )
            )
            continue

        is_centered = role.kind == "centered"
        parsed = _analyze_seed_for_group(
            seed,
            pg if is_centered else stab,
            tol=tol,
            rmsd_max=rmsd_max,
            allow_snap=not is_centered,
        )
        if parsed is None:
            return None
        zs, analysis, linear_pg = parsed
        prepared.append(
            _PreparedSeedSpec(
                seed=seed,
                role=role,
                symbols=syms,
                zs=zs,
                ops=(
                    np.asarray(analysis.operations, dtype=np.float64)
                    if analysis is not None
                    else None
                ),
                frame_xyz=(
                    np.asarray(analysis.frame_xyz, dtype=np.float64)
                    if analysis is not None
                    else None
                ),
                linear_pg=linear_pg,
            )
        )
    return prepared


def _build_seed_blocks(
    prepared_specs: Sequence[_PreparedSeedSpec],
    gdata: _CottonGroupData,
    rng: Generator,
    *,
    tol: float,
    target_nn: float,
    max_span: float,
    has_delta: bool,
    trial: int,
) -> (
    tuple[
        list[np.ndarray],
        list[str],
        list[np.ndarray],
        list[_ParamBlock],
        int,
        int,
        bool,
    ]
    | None
):
    """Orient pre-analyzed rigid seed blocks and construct their affine DOF basis."""
    inv_basis = gdata.inv_basis
    n_inv = len(inv_basis)

    blocks_const: list[np.ndarray] = []
    blocks_syms: list[str] = []
    blocks_rigid: list[np.ndarray] = []
    param_blocks: list[_ParamBlock] = []
    cursor = rigid_id = centered_count = 0
    any_origin = False

    for prep in prepared_specs:
        role = prep.role
        syms_s = prep.symbols
        n_s = len(syms_s)
        if role.kind == "centered":
            if prep.ops is None or prep.frame_xyz is None:
                return None
            rot = align_operations_to_target(prep.ops, gdata.ops, tol=tol, rng=rng)
            if rot is None:
                return None
            xyz_c = prep.frame_xyz @ rot.T
            occ_origin = _origin_occupied(xyz_c, prep.zs)
            if (
                centered_count > 0
                and n_inv == 0
                and trial % 2 == 1
                and not gdata.has_inversion
            ):
                xyz_c = -xyz_c
            any_origin |= occ_origin
            blocks_const.append(xyz_c)
            blocks_syms.extend(syms_s)
            blocks_rigid.append(np.full(n_s, rigid_id, dtype=np.int64))
            rigid_id += 1
            if centered_count > 0 and n_inv > 0:
                rad = max(float(np.max(np.linalg.norm(xyz_c, axis=1))), 0.5 * target_nn)
                inits = [
                    (1.0 if rng.random() < 0.5 else -1.0) * (rad + 0.75 * target_nn)
                    for _ in range(n_inv)
                ]
                _append_polar_params(
                    param_blocks, cursor, cursor + n_s, inv_basis, max_span, inits
                )
            cursor += n_s
            centered_count += 1
        else:
            site = gdata.sites.get(role.site_label or "")
            sampled = (
                _sample_site_interior_unit(gdata, site, rng)
                if site is not None
                else None
            )
            if sampled is None:
                return None
            unit_dir, stab_ops, cosets = sampled
            oriented = _orient_seed_for_stabilizer(
                prep.seed,
                role.site_symmetry,
                stab_ops,
                tol=tol,
                rng=rng,
                prepared=prep,
            )
            if oriented is None:
                return None
            k_mult = len(cosets)
            ext = max(float(np.max(np.linalg.norm(oriented, axis=1))), 0.35 * target_nn)
            end = cursor + k_mult * n_s
            r_hint = max(
                _orbit_radius_hint(k_mult, target_nn), ext + 0.55 * target_nn
            ) * (0.85 + 0.35 * float(rng.random()))
            if not _append_coset_radial_and_polar_params(
                param_blocks,
                cursor,
                end,
                unit_dir,
                cosets,
                inv_basis,
                rng,
                atoms_per_copy=n_s,
                min_radius=_COSET_MIN_RADIUS_FRAC * target_nn,
                max_span=max_span,
                r_init=r_hint,
                add_polar=len(prepared_specs) > 1 or has_delta,
                polar_scale=target_nn,
            ):
                return None
            blocks_const.append(np.vstack([oriented @ g.T for g in cosets]))
            for _ in range(k_mult):
                blocks_syms.extend(syms_s)
                blocks_rigid.append(np.full(n_s, rigid_id, dtype=np.int64))
                rigid_id += 1
            cursor = end

    return (
        blocks_const,
        blocks_syms,
        blocks_rigid,
        param_blocks,
        cursor,
        centered_count,
        any_origin,
    )


def _append_delta_orbit_blocks(
    d_plan: Any,
    blocks_const: list[np.ndarray],
    blocks_syms: list[str],
    blocks_rigid: list[np.ndarray],
    param_blocks: list[_ParamBlock],
    cursor: int,
    gdata: _CottonGroupData,
    z_to_sym: Mapping[int, str],
    rng: Generator,
    *,
    target_nn: float,
    max_span: float,
    trial: int,
    n_total: int,
) -> tuple[list[np.ndarray], list[str], list[np.ndarray], list[_ParamBlock]] | None:
    """Append Wyckoff delta-orbit blocks for ``d_plan`` onto copied seed blocks."""
    d_const = list(blocks_const)
    d_syms = list(blocks_syms)
    d_rigid = list(blocks_rigid)
    d_params = list(param_blocks)
    cur = cursor
    inv_basis = gdata.inv_basis
    n_inv = len(inv_basis)

    if d_plan is not None:
        for o_idx, orbit in enumerate(d_plan.orbits):
            mult = int(orbit.multiplicity)
            d_syms.extend([z_to_sym[int(orbit.atomic_number)]] * mult)
            d_rigid.append(np.full(mult, -1, dtype=np.int64))
            d_const.append(np.zeros((mult, 3), dtype=np.float64))
            start, end = cur, cur + mult
            cur = end
            if int(orbit.degrees_of_freedom) == 0:
                continue
            site = gdata.sites[str(orbit.label)]
            sampled_o = _sample_site_interior_unit(gdata, site, rng)
            if sampled_o is None:
                return None
            u_orb, _, orb_cosets = sampled_o
            proj = np.asarray(site.projector, dtype=np.float64)
            r_init = max(
                _orbit_radius_hint(mult, target_nn), BOND_REPAIR_INSET * target_nn
            ) * (0.8 + 0.4 * float(rng.random()))
            if (
                not _append_coset_radial_and_polar_params(
                    d_params,
                    start,
                    end,
                    u_orb,
                    orb_cosets,
                    inv_basis,
                    rng,
                    atoms_per_copy=1,
                    min_radius=_ORBIT_MIN_RADIUS_FRAC * target_nn,
                    max_span=max_span,
                    r_init=r_init,
                    add_polar=True,
                    polar_scale=1.2 * target_nn,
                    proj=proj,
                )
                and n_inv > 0
            ):
                sgn = 1.0 if ((o_idx + trial) % 2 == 0) else -1.0
                inits = [sgn * (BOND_REPAIR_INSET + 0.45 * o_idx) * target_nn] * n_inv
                _append_polar_params(
                    d_params, start, end, inv_basis, max_span, inits, proj
                )

    if cur != n_total:
        return None
    return d_const, d_syms, d_rigid, d_params


def _pack_and_finalize_blocks(
    d_const: list[np.ndarray],
    d_syms: list[str],
    d_rigid: list[np.ndarray],
    d_params: list[_ParamBlock],
    target_composition: list[str],
    pg: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float,
    steric_floor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    cf_norm: NormalizedConnectivityFactor,
    unique_source_dbs: set[Any],
    unique_source_runs: set[Any],
    solve_budget: list[int],
) -> Atoms | None:
    """Pack affine symmetric blocks with L-BFGS-B and validate the resulting cluster."""
    n_total = len(target_composition)
    basis = np.zeros((len(d_params), n_total, 3), dtype=np.float64)
    bounds: list[tuple[float, float]] = []
    init_theta = np.zeros(len(d_params), dtype=np.float64)
    for k, (st, en, b_slice, bnd, t_init) in enumerate(d_params):
        basis[k, st:en, :] = b_slice
        bounds.append(bnd)
        init_theta[k] = t_init

    if not bounds:
        starts: list[np.ndarray] = []
    else:
        lo_arr = np.asarray([b[0] for b in bounds], dtype=np.float64)
        hi_arr = np.asarray([b[1] for b in bounds], dtype=np.float64)
        starts = [np.clip(init_theta, lo_arr, hi_arr)] + [
            np.clip(
                init_theta + rng.normal(scale=0.65, size=len(bounds)), lo_arr, hi_arr
            )
            for _ in range(2)
        ]
    packed = pack_affine_symmetric_basis(
        np.vstack(d_const),
        basis,
        bounds,
        starts,
        d_syms,
        steric_floor=steric_floor,
        cf_norm=cf_norm,
        rigid_group_ids=np.concatenate(d_rigid),
        clash_weight=4.0,
        allow_uniform_rescale=False,
        max_iter=40,
        ftol=1e-8,
        solve_budget=solve_budget,
    )
    if packed is None:
        return None

    validated = _finalize_validated_symmetric_seed(
        Atoms(symbols=d_syms, positions=packed, pbc=False),
        target_composition,
        pg,
        cell_side=cell_side,
        tol=tol,
        steric_floor=steric_floor,
        connectivity_factor=connectivity_factor,
        skip_geometry_check=True,
    )
    if validated is None:
        return None
    if len(unique_source_dbs) == 1:
        set_tags(validated, scgo_source_db=next(iter(unique_source_dbs)))
    if len(unique_source_runs) == 1:
        set_tags(validated, scgo_source_run_id=next(iter(unique_source_runs)))
    return validated


def assemble_symmetric_seeds(
    seed_specs: Sequence[tuple[Atoms, SymmetricSeedRole]],
    target_composition: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    max_trials: int = 8,
) -> Atoms | None:
    """Assemble rigid seed(s) and optional Wyckoff completion into ``point_group``."""
    if not seed_specs or not target_composition:
        return None
    pg = require_point_group_label(point_group)
    if pg == "C1" or pg in INFINITE_POINT_GROUPS:
        return None

    gdata = _cotton_group_data(pg)
    target_counts = get_composition_counts(target_composition)
    used_counts: Counter[str] = Counter()
    for seed, role in seed_specs:
        for el, cnt in get_composition_counts(seed.get_chemical_symbols()).items():
            used_counts[el] += cnt * int(role.multiplicity)
    if not is_composition_subset(used_counts, target_counts):
        return None

    delta_syms = _compute_composition_delta(used_counts, target_counts)[0]
    delta_zs = symbols_to_atomic_numbers(delta_syms) if delta_syms else []
    target_nn = BOND_REPAIR_INSET * mean_covalent_bond_length_from_zs(
        symbols_to_atomic_numbers(target_composition)
    )
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    cf_norm = normalize_connectivity_factor(connectivity_factor)
    n_total = len(target_composition)
    max_span = max(3.5 * target_nn, 1.3 * target_nn * (n_total ** (1.0 / 3.0)))

    unique_source_dbs = {
        db for s, _ in seed_specs if (db := get_tag(s, "scgo_source_db")) is not None
    }
    unique_source_runs = {
        r for s, _ in seed_specs if (r := get_tag(s, "scgo_source_run_id")) is not None
    }

    delta_plans_all: list[Any]
    if delta_zs:
        origin_blocked = any(role.occupies_origin for _, role in seed_specs)
        candidate_sites = (
            [s for s in gdata.ordered_sites if int(s.degrees_of_freedom) > 0]
            if origin_blocked
            else gdata.ordered_sites
        )
        raw_plans = _get_or_sample_wyckoff_plans(
            pg, candidate_sites, delta_zs, rng, exclude_origin=origin_blocked
        )
        if not raw_plans:
            return None
        delta_plans_all = sorted(
            raw_plans, key=lambda p: _wyckoff_pack_sort_key(p, delta_zs)
        )
    else:
        delta_plans_all = [None]

    z_to_sym = {int(_symbol_to_z[s]): s for s in set(target_composition)}
    n_inv = len(gdata.inv_basis)
    solve_budget = [_MAX_SEED_ASSEMBLY_LBFGS_SOLVES]
    prepared_specs = _prepare_seed_specs(seed_specs, pg, tol=tol, rmsd_max=rmsd_max)
    if prepared_specs is None:
        return None

    for trial in range(max_trials):
        if solve_budget[0] <= 0:
            break
        seed_built = _build_seed_blocks(
            prepared_specs,
            gdata,
            rng,
            tol=tol,
            target_nn=target_nn,
            max_span=max_span,
            has_delta=bool(delta_zs),
            trial=trial,
        )
        if seed_built is None:
            continue
        (
            blocks_const,
            blocks_syms,
            blocks_rigid,
            param_blocks,
            cursor,
            centered_count,
            any_origin,
        ) = seed_built

        compat_plans = [
            p
            for p in delta_plans_all
            if p is None
            or not (
                any_origin and any(int(o.degrees_of_freedom) == 0 for o in p.orbits)
            )
        ][:12]
        if not compat_plans:
            continue

        all_zero_dof = True
        for p_idx in rng.permutation(len(compat_plans))[:3]:
            if solve_budget[0] <= 0:
                break
            appended = _append_delta_orbit_blocks(
                compat_plans[int(p_idx)],
                blocks_const,
                blocks_syms,
                blocks_rigid,
                param_blocks,
                cursor,
                gdata,
                z_to_sym,
                rng,
                target_nn=target_nn,
                max_span=max_span,
                trial=trial,
                n_total=n_total,
            )
            if appended is None:
                continue
            d_const, d_syms, d_rigid, d_params = appended
            if d_params:
                all_zero_dof = False
            validated = _pack_and_finalize_blocks(
                d_const,
                d_syms,
                d_rigid,
                d_params,
                target_composition,
                pg,
                rng,
                cell_side=cell_side,
                tol=tol,
                steric_floor=steric_floor,
                connectivity_factor=connectivity_factor,
                cf_norm=cf_norm,
                unique_source_dbs=unique_source_dbs,
                unique_source_runs=unique_source_runs,
                solve_budget=solve_budget,
            )
            if validated is not None:
                return validated

        if (
            all_zero_dof
            and n_inv == 0
            and (centered_count <= 1 or gdata.has_inversion or trial >= 1)
        ):
            break

    return None


def _iter_pruned_seed_specs(
    per_seed_opts: Sequence[Sequence[tuple[Atoms, SymmetricSeedRole, dict[str, int]]]],
    target_counts: Mapping[str, int],
    gdata: _CottonGroupData,
    *,
    allow_growth: bool,
) -> Iterator[tuple[tuple[Atoms, SymmetricSeedRole], ...]]:
    """Recursively enumerate feasible seed-role combinations with early pruning."""
    n_seeds = len(per_seed_opts)
    is_polar = len(gdata.inv_basis) > 0
    is_centrosymmetric = gdata.has_inversion
    visits = 0

    def _dfs(
        idx: int,
        running: dict[str, int],
        chosen: list[tuple[Atoms, SymmetricSeedRole]],
        centered_count: int,
        any_origin: bool,
    ) -> Iterator[tuple[tuple[Atoms, SymmetricSeedRole], ...]]:
        nonlocal visits
        if visits >= _MAX_SEED_PRODUCT_VISITS:
            return
        if idx == n_seeds:
            visits += 1
            if not allow_growth and any(
                running.get(el, 0) != int(cnt) for el, cnt in target_counts.items()
            ):
                return
            delta_syms = _compute_composition_delta(running, target_counts)[0]
            if not _has_feasible_wyckoff_completion(
                gdata, delta_syms, origin_blocked=any_origin
            ):
                return
            yield tuple(chosen)
            return

        for atoms_s, role, mult_counts in per_seed_opts[idx]:
            if visits >= _MAX_SEED_PRODUCT_VISITS:
                return
            if (
                role.kind == "centered"
                and centered_count >= 1
                and any(
                    not _centered_pair_allowed(
                        is_polar,
                        is_centrosymmetric,
                        prev_role.occupies_origin,
                        role.occupies_origin,
                        _same_centered_seed(prev_atoms, atoms_s),
                    )
                    for prev_atoms, prev_role in chosen
                    if prev_role.kind == "centered"
                )
            ):
                continue
            if any(
                running.get(el, 0) + cnt > int(target_counts.get(el, 0))
                for el, cnt in mult_counts.items()
            ):
                continue
            next_running = dict(running)
            for el, cnt in mult_counts.items():
                next_running[el] = next_running.get(el, 0) + cnt
            chosen.append((atoms_s, role))
            yield from _dfs(
                idx + 1,
                next_running,
                chosen,
                centered_count + (1 if role.kind == "centered" else 0),
                any_origin or role.occupies_origin,
            )
            chosen.pop()

    yield from _dfs(0, {}, [], 0, False)


def grow_or_combine_seeds_symmetric(
    seeds: Sequence[Atoms],
    target_composition: list[str],
    target_point_group: str,
    cell_side: float,
    rng: Generator,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    allow_growth: bool = True,
) -> Atoms | None:
    """Infer compatible roles for ``seeds`` under ``target_point_group`` and assemble."""
    non_empty = [s for s in seeds if len(s) > 0]
    if not non_empty or not target_composition:
        return None
    pg = require_point_group_label(target_point_group)
    if pg == "C1" or pg in INFINITE_POINT_GROUPS:
        return None

    gdata = _cotton_group_data(pg)
    target_counts = get_composition_counts(target_composition)
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    per_seed_opts: list[list[tuple[Atoms, SymmetricSeedRole, dict[str, int]]]] = []
    for idx, seed in enumerate(non_empty):
        base_counts = get_composition_counts(seed.get_chemical_symbols())
        cands = _classify_seed_roles_finite(
            f"seed_{idx}",
            0.0,
            seed,
            target_counts,
            gdata,
            tol=tol,
            rmsd_max=rmsd_max,
            min_distance_factor=steric_floor,
            connectivity_factor=connectivity_factor,
            allow_exact_centered=not allow_growth,
        )
        if not cands:
            return None
        cands.sort(
            key=lambda c: (
                0 if c.role.kind == "centered" else 1,
                0
                if c.role.multiplicity * len(c.atoms) == len(target_composition)
                else 1,
                c.role.multiplicity,
                int(c.role.occupies_origin),
            )
        )
        per_seed_opts.append(
            [
                (
                    c.atoms,
                    c.role,
                    {el: cnt * c.role.multiplicity for el, cnt in base_counts.items()},
                )
                for c in cands
            ]
        )

    for tried, spec in enumerate(
        _iter_pruned_seed_specs(
            per_seed_opts, target_counts, gdata, allow_growth=allow_growth
        ),
        start=1,
    ):
        out = assemble_symmetric_seeds(
            spec,
            target_composition,
            pg,
            rng,
            cell_side=cell_side,
            tol=tol,
            rmsd_max=rmsd_max,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
        )
        if out is not None:
            return out
        if tried >= 12:
            break
    return None


def combine_seeds_symmetric(
    seeds: Sequence[Atoms],
    target_point_group: str,
    cell_side: float,
    rng: Generator,
    *,
    target_composition: list[str] | None = None,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Combine seeds symmetrically (aligned ``G_target`` or coset-replicated), or ``None``."""
    require_point_group_label(target_point_group)
    non_empty = [s for s in seeds if len(s) > 0]
    if not non_empty:
        return Atoms(cell=[cell_side, cell_side, cell_side])
    comp = (
        target_composition
        if target_composition is not None
        else [sym for s in non_empty for sym in s.get_chemical_symbols()]
    )
    if target_composition is None and len(non_empty) > 1:
        collapsed: list[Atoms] = []
        seen_sigs: set[tuple[tuple[str, ...], Any]] = set()
        for seed in non_empty:
            sig = (
                tuple(sorted(seed.get_chemical_symbols())),
                get_structure_signature(seed, precision=3),
            )
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                collapsed.append(seed)
        if len(collapsed) < len(non_empty):
            out = grow_or_combine_seeds_symmetric(
                collapsed,
                comp,
                target_point_group,
                cell_side,
                rng,
                tol=tol,
                rmsd_max=rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
                allow_growth=False,
            )
            if out is not None:
                return out
    return grow_or_combine_seeds_symmetric(
        non_empty,
        comp,
        target_point_group,
        cell_side,
        rng,
        tol=tol,
        rmsd_max=rmsd_max,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        blmin_ratio=blmin_ratio,
        allow_growth=False,
    )


def filter_template_for_point_group(
    atoms: Atoms,
    target_point_group: str,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> Atoms | None:
    """Return a tagged copy if ``atoms`` contains ``target_point_group``, else ``None``."""
    pg = require_point_group_label(target_point_group)
    try:
        sym = analyze_cluster_symmetry(atoms, tol=tol)
    except SCGOValidationError as exc:
        logger.debug("Symmetric seed post-check rejected %s: %s", pg, exc)
        return None
    if pg != "C1" and not contains_required_point_group(
        sym.point_group,
        pg,
        detected_subgroups=sym.subgroups,
        use_known_higher_groups=allow_linear_supergroup(len(atoms), pg),
    ):
        return None
    out = copy_atoms(atoms)
    apply_symmetry_tags(out, sym, target_point_group=pg, broken=False)
    return out
