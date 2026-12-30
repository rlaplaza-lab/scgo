"""NEB band interpolation, rigid fragment Slerp, validation, and single-point prescreening."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.constraints import FixAtoms, FixBondLengths
from ase.mep import NEB
from ase.mep.neb import idpp_interpolate
from scipy.spatial.transform import Rotation, Slerp

from scgo.ase_ga_patches.mutations._projection import project_steric_and_connectivity
from scgo.calculators import torchsim_helpers as _tsh
from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    DEFAULT_NEB_TANGENT_METHOD,
    MAX_SPURIOUS_NEB_BARRIER_EV,
    MIN_FMAX_FLOOR_EV_A,
    NEB_RIGID_FRAGMENT_TOLERANCE_A,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    covalent_radii_array,
    mean_covalent_bond_length,
)
from scgo.initialization.geometry_helpers import union_find_components_from_edges
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.pair_selection_defaults import (
    resolve_max_endpoint_mismatch,
    resolve_pair_selection_gates,
)
from scgo.system_types import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
)
from scgo.ts_search.neb_alignment import (
    FROZEN_CORE_SNAP_TOL_A,
    _fixed_atom_mask,
    align_and_polish_frozen_core_pair,
    align_endpoints_for_interpolation,
    align_product_for_neb,
)
from scgo.ts_search.neb_checkpoint import (
    _UNSET,
    _clear_cached_energy_tags,
    _extract_relaxed_forces,
    _Unset,
    _validate_neb_endpoint_species,
    attach_singlepoint_from_relax_output,
)
from scgo.ts_search.neb_endpoints import (
    apply_endpoint_constraints_to_band,
    prepare_neb_endpoints,
)
from scgo.ts_search.neb_surface import (
    _bond_edge_set,
    _cell_array,
    _effective_mic_pbc,
    extract_fixbondlengths_pairs,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    dense_mst_from_weights,
    find_mic_fast,
    pairwise_distances,
    rotation_matrix_a_to_b,
    triu_indices_cached,
    unwrap_fragment_positions,
)
from scgo.utils.geometry_math import (
    kabsch_rotation as _kabsch_rotation,
)
from scgo.utils.helpers import (
    extract_energy_from_atoms,
    temporary_relaxer_preserve_frame,
)
from scgo.utils.logging import (
    get_logger,
    log_warning_v,
)
from scgo.utils.search_budget import auto_niter_ts
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
    normalize_neb_interpolation_method,
)
from scgo.utils.validation import (
    extract_fixatoms_indices,
    validate_atoms,
    validate_int_bounds,
)

logger = get_logger(__name__)

MIN_NEB_ENDPOINT_DISPLACEMENT_A: float = 0.30
_MIN_DISP_D_COV_FRAC: float = 0.11
_MIN_DISP_BOUNDS_A: tuple[float, float] = (0.15, 0.35)

_NEB_AUTO_IMAGES_ADS_FLOOR: int = 7
_NEB_AUTO_IMAGES_BARE_FLOOR: int = 5
_NEB_AUTO_IMAGES_CAP: int = 11
_NEB_AUTO_TARGET_SPACING_FRAC: float = 0.40
_NEB_AUTO_TARGET_D_COV_FLOOR_A: float = 2.0
_NEB_AUTO_SPRING_ADS_NUM: float = 2.60
_NEB_AUTO_SPRING_ADS_D_COV_FLOOR_A: float = 2.1
_NEB_AUTO_SPRING_ADS_BOUNDS: tuple[float, float] = (0.42, 0.56)
_NEB_AUTO_SPRING_BARE_NUM: float = 0.58
_NEB_AUTO_SPRING_BARE_D_COV_FLOOR_A: float = 2.2
_NEB_AUTO_SPRING_BARE_BOUNDS: tuple[float, float] = (0.08, 0.15)
_NEB_AUTO_FMAX_SCALE_BOUNDS: tuple[float, float] = (0.6, 3.0)
_NEB_AUTO_STEPS_REGIME_ADS: tuple[float, int] = (2.2, 2500)
_NEB_AUTO_STEPS_REGIME_SURF: tuple[float, int] = (1.5, 1400)
_NEB_AUTO_STEPS_REGIME_GAS: tuple[float, int] = (1.0, 800)

_NEB_STAGE1_ASE_MIN_FMAX: float = 0.15
_NEB_STAGE1_TORCHSIM_MIN_FMAX: float = 0.30
_NEB_STAGE1_TORCHSIM_MAX_STEPS_CAP: int = 200
_NEB_TWO_STAGE_ADS_BARRIER_FLOOR_EV: float = 0.30
_NEB_IDPP_REFINE_FMAX: float = 0.1
_NEB_IDPP_REFINE_STEPS: int = 60
_IDPP_STERIC_CLASH_FACTOR: float = 0.55
_IDPP_OVERLAP_MIN_SEP_A: float = 0.05
_IDPP_OVERLAP_MARGIN_A: float = 0.01
_IDPP_OVERLAP_MAX_PASSES: int = 6
_IDPP_STERIC_PROJECT_MAX_STEPS: int = 6
_SCAFFOLD_MIN_EDGE_A: float = 1e-6
_SCAFFOLD_MIN_REL_AREA: float = 1e-3
_SCAFFOLD_MIN_REL_VOL: float = 1e-3
_NEB_CART_DISP_D_COV_MULT: float = 2.4
_NEB_CART_DISP_GATE_MULT: float = 3.0

MAX_ENDPOINT_ENERGY_DRIFT_EV: float = 0.5


def _image_potential_energy(atoms: Atoms) -> float:
    """Return image energy from attached calculator, or cached metadata when detached.

    A stale or incomplete attached calculator (e.g. a ``SinglePointCalculator``
    invalidated by a geometry change) fails closed with ``SCGORuntimeError``
    rather than silently returning stale metadata tags.
    """
    if atoms.calc is not None:
        try:
            return float(atoms.get_potential_energy())
        except (PropertyNotImplementedError, AttributeError) as exc:
            raise SCGORuntimeError(
                'The property "energy" is not available on NEB image calculator '
                "(calculator results are missing or stale for the current geometry)."
            ) from exc
    stored = get_tag(atoms, "potential_energy", default=None)
    if stored is not None:
        return float(stored)
    extracted = extract_energy_from_atoms(atoms)
    if extracted is not None:
        return float(extracted)
    raise SCGORuntimeError(
        'The property "energy" is not available on NEB image '
        "(no calculator energy and no cached potential_energy metadata)."
    )


def _image_has_cached_forces(img: Atoms) -> bool:
    """True when ``img`` already carries cached PES energy and forces without computing."""
    calc = img.calc
    if calc is None:
        return False
    results = getattr(calc, "results", None)
    if not isinstance(results, dict):
        return False
    if results.get("forces") is None or results.get("energy") is None:
        return False
    check_state = getattr(calc, "check_state", None)
    if callable(check_state):
        try:
            if check_state(img):
                return False
        except (AttributeError, TypeError, ValueError):
            return False
    return True


def _anchor_centered_points_are_collinear(centered: np.ndarray) -> bool:
    """True when all rows of ``centered`` lie on one line through the origin."""
    pts = np.asarray(centered, dtype=float)
    if len(pts) < 3:
        return True
    norms = np.linalg.norm(pts, axis=1)
    nonzero = pts[norms > 1e-8]
    if len(nonzero) < 2:
        return True
    direction = nonzero[0] / float(np.linalg.norm(nonzero[0]))
    for row in nonzero[1:]:
        cross = np.cross(direction, row)
        if float(np.linalg.norm(cross)) > 1e-8 * max(float(np.linalg.norm(row)), 1.0):
            return False
    return True


def _fragment_endpoint_distances_agree(
    reactant: Atoms,
    product: Atoms,
    members: Sequence[int],
    *,
    tol: float,
    mic: bool,
    n_slab: int = 0,
) -> bool:
    """True when every pairwise distance inside ``members`` agrees within ``tol``."""
    idx = np.asarray([int(i) for i in members], dtype=int)
    if idx.size < 2:
        return True
    d_r = pairwise_distances(
        reactant.get_positions()[idx],
        cell=reactant.cell,
        pbc=_effective_mic_pbc(reactant, n_slab=n_slab),
        use_mic=mic,
        require_any_pbc=True,
    )
    d_p = pairwise_distances(
        product.get_positions()[idx],
        cell=product.cell,
        pbc=_effective_mic_pbc(product, n_slab=n_slab),
        use_mic=mic,
        require_any_pbc=True,
    )
    return bool(np.all(np.abs(d_r - d_p) <= tol))


def _min_distance_to_support(
    point: np.ndarray,
    support: np.ndarray,
    *,
    cell: np.ndarray | None,
    pbc: np.ndarray | list[bool] | None,
    mic: bool,
) -> float:
    """Nearest distance from ``point`` to any row of ``support``."""
    if len(support) == 0:
        return float("inf")
    dlt = np.asarray(support, dtype=float) - np.asarray(point, dtype=float).reshape(
        1, 3
    )
    if mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        dlt, _ = find_mic_fast(dlt, cell, pbc)
    return float(np.linalg.norm(dlt, axis=1).min())


def _select_fragment_anchor(
    reactant: Atoms,
    product: Atoms,
    members: Sequence[int],
    support_indices: Sequence[int],
    *,
    mic: bool,
    n_slab: int = 0,
) -> int:
    """Fragment atom bound to the support at both endpoints.

    Picks ``argmin_i max(d_reactant(i), d_product(i))`` so a binding-atom flip
    cannot choose an atom that is only mediocre at each end.
    """
    idx = [int(i) for i in members]
    if len(idx) == 1:
        return idx[0]
    support = [int(i) for i in support_indices]
    if not support:
        return idx[0]
    r_pos = reactant.get_positions()
    p_pos = product.get_positions()
    r_sup = r_pos[support]
    p_sup = p_pos[support]
    cell = _cell_array(reactant.cell) if mic else None
    pbc = _effective_mic_pbc(reactant, n_slab=n_slab) if mic else None
    best_i = idx[0]
    best_score = float("inf")
    for atom_i in idx:
        d_r = _min_distance_to_support(
            r_pos[atom_i], r_sup, cell=cell, pbc=pbc, mic=mic
        )
        d_p = _min_distance_to_support(
            p_pos[atom_i], p_sup, cell=cell, pbc=pbc, mic=mic
        )
        score = max(d_r, d_p)
        if score < best_score - 1e-12 or (
            abs(score - best_score) <= 1e-12 and atom_i < best_i
        ):
            best_score = score
            best_i = atom_i
    return best_i


def _rigid_pose_rotation(
    src_centered: np.ndarray,
    dst_centered: np.ndarray,
    *,
    exclude_row: int | None = None,
) -> np.ndarray:
    """Geodesic 3D rotation mapping ``src_centered`` onto ``dst_centered``.

    Uses minimal-angle ``rotation_matrix_a_to_b`` for collinear/diatomic
    fragments so zero singular values never introduce spurious axial twist.
    """
    if _anchor_centered_points_are_collinear(
        src_centered
    ) or _anchor_centered_points_are_collinear(dst_centered):
        norms = np.linalg.norm(src_centered, axis=1)
        if exclude_row is not None:
            norms[exclude_row] = -1.0
        far = int(np.argmax(norms))
        return rotation_matrix_a_to_b(src_centered[far], dst_centered[far]).T
    return _kabsch_rotation(dst_centered, src_centered).T


def _fragment_pose_rotation(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    anchor_row: int,
) -> np.ndarray:
    """Rotation about the anchor taking reactant fragment coords onto the product."""
    src_c = np.asarray(src, dtype=float) - np.asarray(src[anchor_row], dtype=float)
    dst_c = np.asarray(dst, dtype=float) - np.asarray(dst[anchor_row], dtype=float)
    return _rigid_pose_rotation(src_c, dst_c, exclude_row=anchor_row)


def _unwrap_fragment_about_row(
    pts: np.ndarray,
    ref_row: int,
    atoms: Atoms,
    *,
    n_slab: int = 0,
) -> np.ndarray:
    """Unwrap a fragment's internal vectors about ``ref_row`` under PBC when active."""
    arr = np.asarray(pts, dtype=float)
    if len(arr) <= 1 or not atoms_has_periodic_cell(atoms):
        return arr
    cell = _cell_array(atoms.cell)
    pbc_eff = _effective_mic_pbc(atoms, n_slab=n_slab)
    if ref_row == 0:
        return unwrap_fragment_positions(arr, cell, pbc_eff, use_mic=True)
    swapped = arr.copy()
    swapped[[0, ref_row]] = swapped[[ref_row, 0]]
    unwrapped = unwrap_fragment_positions(swapped, cell, pbc_eff, use_mic=True)
    unwrapped[[0, ref_row]] = unwrapped[[ref_row, 0]]
    return unwrapped


def _place_rigid_fragment_about_anchor(
    images: list[Atoms],
    members: Sequence[int],
    anchor: int,
    *,
    reactant: np.ndarray,
    product: np.ndarray,
    n_slab: int = 0,
) -> None:
    """Rebuild interior images from a rigid pose about ``anchor`` (IDPP path)."""
    idx = np.asarray([int(i) for i in members], dtype=int)
    anchor_i = int(anchor)
    local = {int(g): li for li, g in enumerate(idx.tolist())}
    if anchor_i not in local:
        raise SCGOValidationError("anchor must be a member of the fragment")
    anchor_row = local[anchor_i]
    src = _unwrap_fragment_about_row(
        reactant[idx], anchor_row, images[0], n_slab=n_slab
    )
    dst = _unwrap_fragment_about_row(
        product[idx], anchor_row, images[-1], n_slab=n_slab
    )
    rot = _fragment_pose_rotation(src, dst, anchor_row=anchor_row)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3), rot])))
    src_rel = src - src[anchor_row]
    n_img = len(images)
    for k in range(1, n_img - 1):
        t = k / (n_img - 1)
        rot_t = slerp([t]).as_matrix()[0]
        pos = images[k].get_positions()
        anchor_t = pos[anchor_i]
        pos[idx] = anchor_t + src_rel @ rot_t
        images[k].set_positions(pos, apply_constraint=False)


def _adsorbate_fragment_slices(
    *,
    n_slab: int,
    n_core: int,
    fragment_lengths: Sequence[int],
) -> list[list[int]]:
    """Global atom indices for each adsorbate fragment block."""
    cursor = int(n_slab) + int(n_core)
    slices: list[list[int]] = []
    for frag_len in fragment_lengths:
        n = int(frag_len)
        slices.append(list(range(cursor, cursor + n)))
        cursor += n
    return slices


def _support_indices_for_anchor(
    *,
    n_slab: int,
    n_core: int,
) -> list[int]:
    """Cluster block when present; otherwise the slab (surface-adsorbate)."""
    n_slab_i = int(n_slab)
    n_core_i = int(n_core)
    if n_core_i > 0:
        return list(range(n_slab_i, n_slab_i + n_core_i))
    if n_slab_i > 0:
        return list(range(n_slab_i))
    return []


def resolve_min_neb_endpoint_displacement(
    symbols: Sequence[str] | None = None,
) -> float:
    """Minimum mobile endpoint travel (Å) separating distinct minima (~0.11 * d_cov)."""
    if not symbols:
        return MIN_NEB_ENDPOINT_DISPLACEMENT_A
    d_cov = mean_covalent_bond_length(list(symbols))
    return float(np.clip(_MIN_DISP_D_COV_FRAC * d_cov, *_MIN_DISP_BOUNDS_A))


def resolve_neb_band_params(
    reactant: Atoms | None = None,
    product: Atoms | None = None,
    *,
    neb_n_images: int | str | None = "auto",
    neb_spring_constant: float | str | None = "auto",
    neb_steps: int | str | None = "auto",
    system_type: SystemType | None = None,
    n_slab: int = 0,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    mobile_symbols: Sequence[str] | None = None,
    mic: bool = False,
) -> tuple[int, float, int]:
    """Resolve ``(n_images, spring_constant, neb_steps)`` from path arc-length & covalent radii."""
    has_ads = bool(
        system_type is not None and get_system_policy(system_type).has_adsorbate
    )
    uses_surf = bool(
        system_type is not None and get_system_policy(system_type).uses_surface
    )
    n_slab_i = max(0, int(n_slab))
    if mobile_symbols is not None:
        syms = list(mobile_symbols)
    elif reactant is not None and len(reactant) > n_slab_i:
        syms = list(reactant.get_chemical_symbols()[n_slab_i:])
    elif reactant is not None:
        syms = list(reactant.get_chemical_symbols())
    else:
        syms = []
    d_cov = mean_covalent_bond_length(syms)

    # Compute max per-atom travel d_max when endpoints exist.
    d_max = 0.0
    if reactant is not None and product is not None and len(reactant) == len(product):
        dlt = np.asarray(product.get_positions()[n_slab_i:], dtype=float) - np.asarray(
            reactant.get_positions()[n_slab_i:], dtype=float
        )
        if dlt.size > 0:
            if mic and bool(np.any(reactant.pbc)):
                dlt_mic, _ = find_mic_fast(
                    dlt,
                    _cell_array(reactant.cell),
                    _effective_mic_pbc(reactant, n_slab=n_slab_i),
                )
                dlt = np.asarray(dlt_mic, dtype=float)
            d2 = np.sum(dlt * dlt, axis=1)
            if float(np.sum(d2)) > 1e-12:
                d_max = float(np.sqrt(np.max(d2)))

    if neb_n_images is None or is_auto_sentinel(neb_n_images):
        floor_imgs = (
            _NEB_AUTO_IMAGES_ADS_FLOOR if has_ads else _NEB_AUTO_IMAGES_BARE_FLOOR
        )
        if d_max <= 1e-8:
            resolved_imgs = floor_imgs
        else:
            # Elementary hops span ~2.0-2.8 Å even for light adsorbates (OH/H on slab);
            # M interior images divide d_max into (M + 1) segments.
            target_spacing = _NEB_AUTO_TARGET_SPACING_FRAC * max(
                d_cov, _NEB_AUTO_TARGET_D_COV_FLOOR_A
            )
            raw_imgs = int(np.ceil(d_max / target_spacing)) - 1
            resolved_imgs = int(np.clip(raw_imgs, floor_imgs, _NEB_AUTO_IMAGES_CAP))
    else:
        resolved_imgs = validate_int_bounds("neb_n_images", neb_n_images, min_val=1)

    if neb_spring_constant is None or is_auto_sentinel(neb_spring_constant):
        k_num, k_floor, k_bounds = (
            (
                _NEB_AUTO_SPRING_ADS_NUM,
                _NEB_AUTO_SPRING_ADS_D_COV_FLOOR_A,
                _NEB_AUTO_SPRING_ADS_BOUNDS,
            )
            if has_ads
            else (
                _NEB_AUTO_SPRING_BARE_NUM,
                _NEB_AUTO_SPRING_BARE_D_COV_FLOOR_A,
                _NEB_AUTO_SPRING_BARE_BOUNDS,
            )
        )
        resolved_k = float(np.clip(k_num / (max(k_floor, d_cov) ** 2), *k_bounds))
    else:
        resolved_k = float(neb_spring_constant)

    if neb_steps is None or is_auto_sentinel(neb_steps):
        base_steps = auto_niter_ts(syms)
        img_scale = max(1.0, float(resolved_imgs + 1) / 6.0)
        fmax_scale = float(
            np.clip(
                (DEFAULT_FMAX_THRESHOLD / max(MIN_FMAX_FLOOR_EV_A, float(fmax))) ** 0.5,
                *_NEB_AUTO_FMAX_SCALE_BOUNDS,
            )
        )
        regime_mult, regime_floor = (
            _NEB_AUTO_STEPS_REGIME_ADS
            if has_ads
            else (
                _NEB_AUTO_STEPS_REGIME_SURF if uses_surf else _NEB_AUTO_STEPS_REGIME_GAS
            )
        )
        resolved_steps = max(
            regime_floor, round(base_steps * img_scale * fmax_scale * regime_mult)
        )
    else:
        resolved_steps = int(neb_steps)

    return resolved_imgs, resolved_k, resolved_steps


def band_uses_mic(mic: bool, product: Atoms | None) -> bool:
    """True when MIC applies to endpoint displacements (false if moiety unwrap broke MIC)."""
    return bool(
        mic and not (product is not None and product.info.get("scgo_moiety_breaks_mic"))
    )


def resolve_neb_band_params_for_cfg(
    neb_cfg: NebRunConfig,
    *,
    reactant: Atoms | None = None,
    product: Atoms | None = None,
    neb_n_images: int | str | None = None,
    neb_spring_constant: float | str | None = None,
    neb_steps: int | str | None = None,
    system_type: SystemType | None = None,
    mobile_symbols: Sequence[str] | None = None,
) -> tuple[int, float, int]:
    """Resolve ``(n_images, spring_constant, neb_steps)`` from ``neb_cfg`` and optional endpoints."""
    return resolve_neb_band_params(
        reactant,
        product,
        neb_n_images=neb_cfg.neb_n_images if neb_n_images is None else neb_n_images,
        neb_spring_constant=(
            neb_cfg.neb_spring_constant
            if neb_spring_constant is None
            else neb_spring_constant
        ),
        neb_steps=neb_cfg.neb_steps if neb_steps is None else neb_steps,
        system_type=neb_cfg.system_type if system_type is None else system_type,
        n_slab=neb_cfg.n_slab,
        fmax=float(neb_cfg.neb_fmax),
        mobile_symbols=mobile_symbols,
        mic=band_uses_mic(neb_cfg.neb_interpolation_mic, product),
    )


def _filter_agreed_bond_pairs(
    reactant: Atoms,
    product: Atoms,
    pairs: Sequence[tuple[int, int]],
    *,
    tol: float,
    mic: bool,
    exclude_atoms: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Filter ``(i, j)`` pairs whose endpoint distances agree within ``tol``."""
    skip = exclude_atoms or set()
    agreed: list[tuple[int, int]] = []
    for a, b in pairs:
        i, j = int(a), int(b)
        if i in skip or j in skip:
            continue
        d_r = float(reactant.get_distance(i, j, mic=mic))
        d_p = float(product.get_distance(i, j, mic=mic))
        if abs(d_r - d_p) <= tol:
            agreed.append((i, j))
    return agreed


def _agreed_fixbondlengths_pairs(
    reactant: Atoms,
    product: Atoms,
    *,
    tol: float,
    mic: bool,
    exclude_atoms: set[int] | None = None,
    fixed_atoms: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Return ``(i, j)`` ``FixBondLengths`` pairs whose endpoint lengths agree within ``tol``."""
    fixed = fixed_atoms or set()
    raw_pairs = [
        (a, b)
        for a, b in extract_fixbondlengths_pairs(reactant)
        if not (a in fixed and b in fixed)
    ]
    return _filter_agreed_bond_pairs(
        reactant, product, raw_pairs, tol=tol, mic=mic, exclude_atoms=exclude_atoms
    )


def _relieve_zero_overlaps_for_idpp(
    sub_images: list[Atoms],
    idx: np.ndarray,
    *,
    fixed_sub: list[int],
    sub_bonds: list[tuple[int, int]],
    mic: bool,
    n_slab: int,
) -> None:
    """Nudge exact/near-zero overlaps on interior seeds so IDPP 1/r^4 never hits NaN."""
    fixed_or_slab = set(fixed_sub) | {
        loc_i for loc_i, g_i in enumerate(idx.tolist()) if int(g_i) < int(n_slab)
    }
    bond_groups = union_find_components_from_edges(sub_bonds) if sub_bonds else {}
    atom_group = {
        a: sgrp for grp in bond_groups.values() for sgrp in (sorted(grp),) for a in sgrp
    }
    movable_group = {
        a: grp for a, grp in atom_group.items() if fixed_or_slab.isdisjoint(grp)
    }
    pbc_eff = _effective_mic_pbc(sub_images[0], n_slab=n_slab)
    cell_arr = _cell_array(sub_images[0].cell)
    use_mic_eff = bool(mic and np.any(pbc_eff))
    fallback_dirs = np.eye(3, dtype=float)[[2, 0, 1]]  # +z first (lifts off slabs)
    for sub_img in sub_images[1:-1]:
        pos_s = sub_img.get_positions().copy()
        changed = False
        for pass_idx in range(_IDPP_OVERLAP_MAX_PASSES):
            dmat = pairwise_distances(
                pos_s,
                cell=sub_img.cell,
                pbc=pbc_eff,
                use_mic=mic,
                require_any_pbc=True,
            )
            np.fill_diagonal(dmat, np.inf)
            rows, cols = np.where(np.triu(dmat < _IDPP_OVERLAP_MIN_SEP_A, k=1))
            moved = False
            for a_i, b_i in zip(rows.tolist(), cols.tolist(), strict=True):
                a_fix, b_fix = a_i in fixed_or_slab, b_i in fixed_or_slab
                if a_fix and b_fix:
                    continue
                dv = pos_s[b_i] - pos_s[a_i]
                if use_mic_eff:
                    dv_mic, _ = find_mic_fast(dv.reshape(1, 3), cell_arr, pbc_eff)
                    dv = np.asarray(dv_mic, dtype=float).reshape(3)
                dist = float(np.linalg.norm(dv))
                if dist >= _IDPP_OVERLAP_MIN_SEP_A:
                    continue
                if dist > 1e-8:
                    unit = dv / dist
                elif n_slab > 0 and pass_idx == 0:
                    unit = fallback_dirs[0]
                else:
                    unit = fallback_dirs[(pass_idx + a_i + b_i) % 3]
                step = unit * (
                    (_IDPP_OVERLAP_MIN_SEP_A - dist) + _IDPP_OVERLAP_MARGIN_A
                )
                same_grp = (
                    a_i in atom_group
                    and b_i in atom_group
                    and atom_group[a_i] == atom_group[b_i]
                )
                grp_a = [a_i] if same_grp else movable_group.get(a_i, [a_i])
                grp_b = [b_i] if same_grp else movable_group.get(b_i, [b_i])
                if a_fix:
                    pos_s[grp_b] += step
                elif b_fix:
                    pos_s[grp_a] -= step
                else:
                    pos_s[grp_a] -= 0.5 * step
                    pos_s[grp_b] += 0.5 * step
                moved = changed = True
            if not moved:
                break
        if changed:
            sub_img.set_positions(pos_s, apply_constraint=False)


def _interpolate_band_subset(
    images: list[Atoms],
    subset_indices: Sequence[int],
    *,
    method: str,
    mic: bool,
    linear_mic: bool | None = None,
    n_slab: int = 0,
    fixed_global_indices: set[int] | None = None,
    agreed_bond_pairs: Sequence[tuple[int, int]] = (),
) -> None:
    """Run continuous-seed linear + periodic-constrained IDPP on an atom subset."""
    idx = np.asarray(sorted({int(i) for i in subset_indices}), dtype=int)
    if len(idx) == 0 or len(images) < 3:
        return
    n_interior = len(images) - 2
    react = images[0]
    prod = images[-1]
    r_pos = react.get_positions()[idx].copy()
    p_pos = prod.get_positions()[idx].copy()
    g_to_loc = {int(g_i): loc_i for loc_i, g_i in enumerate(idx.tolist())}
    fixed_sub = (
        [
            loc_i
            for loc_i, g_i in enumerate(idx.tolist())
            if int(g_i) in fixed_global_indices
        ]
        if fixed_global_indices
        else []
    )
    if fixed_sub:
        p_pos[fixed_sub] = r_pos[fixed_sub]
        if len(fixed_sub) >= len(idx):
            for full in images:
                pos = full.get_positions()
                pos[idx] = r_pos
                full.set_positions(pos, apply_constraint=False)
            return

    sub_bonds = [
        (g_to_loc[a], g_to_loc[b])
        for a, b in agreed_bond_pairs
        if a in g_to_loc
        and b in g_to_loc
        and not (g_to_loc[a] in fixed_sub and g_to_loc[b] in fixed_sub)
    ]

    sub0 = Atoms(
        numbers=react.numbers[idx],
        positions=r_pos,
        cell=react.cell,
        pbc=react.pbc,
    )
    sub1 = Atoms(
        numbers=prod.numbers[idx],
        positions=p_pos,
        cell=prod.cell,
        pbc=prod.pbc,
    )
    sub_images = [sub0] + [sub0.copy() for _ in range(n_interior)] + [sub1]
    neb_seed = NEB(sub_images, method=DEFAULT_NEB_TANGENT_METHOD)
    seed_mic = mic if linear_mic is None else bool(linear_mic)
    neb_seed.interpolate(method="linear", mic=seed_mic, apply_constraint=False)

    # Seed agreed rigid bond components smoothly so rotating fragments never
    # collapse along the linear chord before constrained IDPP runs.
    if sub_bonds:
        _restore_agreed_fixbondlengths_on_subset(
            neb_seed.images,
            sub_bonds,
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            mic=mic,
            com_mic=seed_mic,
            n_slab=n_slab,
        )

    if normalize_neb_interpolation_method(method) == "idpp":
        _relieve_zero_overlaps_for_idpp(
            neb_seed.images,
            idx,
            fixed_sub=fixed_sub,
            sub_bonds=sub_bonds,
            mic=mic,
            n_slab=n_slab,
        )
        sub_constraints: list[Any] = []
        if fixed_sub:
            sub_constraints.append(FixAtoms(indices=fixed_sub))
        if sub_bonds:
            sub_constraints.append(FixBondLengths(sub_bonds))
        if sub_constraints:
            for sub_img in neb_seed.images:
                sub_img.set_constraint([c.copy() for c in sub_constraints])
            neb_idpp: NEB = _ConstrainedNEB(
                neb_seed.images, method=DEFAULT_NEB_TANGENT_METHOD
            )
        else:
            neb_idpp = neb_seed
        idpp_interpolate(images=neb_idpp, traj=None, log=None, mic=mic)

    for full, sub in zip(images, neb_seed.images, strict=True):
        pos = full.get_positions()
        sub_pos = sub.get_positions()
        if fixed_sub:
            sub_pos = sub_pos.copy()
            sub_pos[fixed_sub] = r_pos[fixed_sub]
        pos[idx] = sub_pos
        full.set_positions(pos, apply_constraint=False)


def _slerp_rigid_fragment_about_com(
    images: list[Atoms],
    member_indices: np.ndarray,
    *,
    reactant_pos: np.ndarray,
    product_pos: np.ndarray,
    mic: bool = False,
    n_slab: int = 0,
) -> None:
    """Interpolate a rigid fragment across interior ``images`` via Kabsch + COM Slerp."""
    src = _unwrap_fragment_about_row(
        reactant_pos[member_indices], 0, images[0], n_slab=n_slab
    )
    dst = _unwrap_fragment_about_row(
        product_pos[member_indices], 0, images[-1], n_slab=n_slab
    )
    com_r = src.mean(axis=0)
    com_p = dst.mean(axis=0)
    src_rel = src - com_r
    rot = _rigid_pose_rotation(src_rel, dst - com_p)
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3), rot])))
    d_com = com_p - com_r
    if mic and atoms_has_periodic_cell(images[0]):
        d_com_mic, _ = find_mic_fast(
            d_com.reshape(1, 3),
            _cell_array(images[0].cell),
            _effective_mic_pbc(images[0], n_slab=n_slab),
        )
        d_com = np.asarray(d_com_mic, dtype=float).reshape(3)
    n_img = len(images)
    for k in range(1, n_img - 1):
        t = k / (n_img - 1)
        rot_t = slerp([t]).as_matrix()[0]
        com_t = com_r + t * d_com
        pos = images[k].get_positions()
        pos[member_indices] = com_t + src_rel @ rot_t
        images[k].set_positions(pos, apply_constraint=False)


def _restore_agreed_fixbondlengths_on_subset(
    sub_images: list[Atoms],
    sub_bonds: Sequence[tuple[int, int]],
    *,
    tol: float,
    mic: bool,
    com_mic: bool | None = None,
    n_slab: int = 0,
) -> None:
    """Seed rigid-pose rotation on ``sub_images`` for agreed ``FixBondLengths`` components."""
    if len(sub_images) < 3 or not sub_bonds:
        return
    edges = _filter_agreed_bond_pairs(
        sub_images[0], sub_images[-1], sub_bonds, tol=tol, mic=mic
    )
    if not edges:
        return
    r_pos = sub_images[0].get_positions()
    p_pos = sub_images[-1].get_positions()
    eff_com_mic = mic if com_mic is None else bool(com_mic)
    groups = union_find_components_from_edges(edges)
    for members in groups.values():
        if len(members) < 2:
            continue
        m_idx = np.asarray(sorted(members), dtype=int)
        _slerp_rigid_fragment_about_com(
            sub_images,
            m_idx,
            reactant_pos=r_pos,
            product_pos=p_pos,
            mic=eff_com_mic,
            n_slab=n_slab,
        )


def _minimally_rigid_scaffold_edges(
    members: Sequence[int],
    positions: np.ndarray,
    *,
    atoms: Atoms | None = None,
    n_slab: int = 0,
) -> list[tuple[int, int]]:
    """Return a minimally rigid 3D trilateration edge set (3n-6 edges for n >= 4).

    Collinear fragments with ``n >= 3`` (e.g., ``CO2``, ``HCN``) and planar or
    collinear fragments with ``n >= 4`` (e.g., ``H2CO``, ``HCOO``, ``CO3``,
    ``NO3``, ``C2H2``, benzene) have rank-deficient all-pairs / 4-point
    tetrahedron Jacobians under ``FixBondLengths``; for those, fall back to
    covalent bonded-graph edges (or a Euclidean spanning tree).
    """
    idx = [int(m) for m in members]
    n = len(idx)
    if n < 2:
        return []
    if n == 2:
        return [(idx[0], idx[1])]
    pts = np.asarray(positions, dtype=float)[idx]
    if atoms is not None and atoms_has_periodic_cell(atoms):
        pts = _unwrap_fragment_about_row(pts, 0, atoms, n_slab=n_slab)

    def _fallback_edges() -> list[tuple[int, int]]:
        if atoms is not None:
            sub = atoms[idx]
            bond_edges = sorted(
                {
                    (min(idx[u], idx[v]), max(idx[u], idx[v]))
                    for u, v in _bond_edge_set(
                        sub, None, use_mic=atoms_has_periodic_cell(atoms)
                    )
                }
            )
            if bond_edges:
                return bond_edges
        _bn, mst_edges = dense_mst_from_weights(pairwise_distances(pts))
        return [(min(idx[u], idx[v]), max(idx[u], idx[v])) for u, v, _w in mst_edges]

    d0 = np.linalg.norm(pts - pts[0], axis=1)
    a1 = int(np.argmax(d0)) or 1
    v01 = pts[a1] - pts[0]
    len01 = float(np.linalg.norm(v01))
    areas = np.linalg.norm(np.cross(pts - pts[0], v01), axis=1)
    areas[[0, a1]] = -1.0
    a2 = int(np.argmax(areas))
    max_area = float(areas[a2])
    scale = max(len01, 1.0)
    if len01 < _SCAFFOLD_MIN_EDGE_A or max_area < _SCAFFOLD_MIN_REL_AREA * (scale**2):
        return _fallback_edges()
    if n == 3:
        return [(idx[0], idx[1]), (idx[0], idx[2]), (idx[1], idx[2])]

    vols = np.abs((pts - pts[0]) @ np.cross(v01, pts[a2] - pts[0]))
    vols[[0, a1, a2]] = -1.0
    a3 = int(np.argmax(vols))
    max_vol = float(vols[a3])
    if max_vol < _SCAFFOLD_MIN_REL_VOL * (scale**3):
        return _fallback_edges()
    if n == 4:
        return [(idx[a], idx[b]) for a in range(4) for b in range(a + 1, 4)]
    core_local = (0, a1, a2, a3)
    core = [idx[k] for k in core_local]
    edges = [(core[i], core[j]) for i in range(4) for j in range(i + 1, 4)]
    core_set = set(core_local)
    edges.extend(
        (anc, g_i)
        for loc_i, g_i in enumerate(idx)
        if loc_i not in core_set
        for anc in core[:3]
    )
    return edges


def _apply_rigid_adsorbate_pose_interpolation(
    images: list[Atoms],
    *,
    method: str,
    mic: bool,
    linear_mic: bool | None = None,
    n_slab: int,
    n_core: int,
    fragment_lengths: Sequence[int],
    tol: float,
    fixed_global_indices: set[int] | None = None,
    agreed_bond_pairs: Sequence[tuple[int, int]] = (),
) -> set[int]:
    """Seed rigid adsorbate poses about binding anchors, then refine jointly via constrained IDPP."""
    if len(images) < 3:
        return set()
    reactant = images[0]
    product = images[-1]
    r_pos = reactant.get_positions()
    p_pos = product.get_positions()
    support = _support_indices_for_anchor(n_slab=n_slab, n_core=n_core)
    ads_start = int(n_slab) + int(n_core)
    idpp_indices: list[int] = list(range(ads_start))
    posed_atoms: set[int] = set()
    rigid_specs: list[tuple[list[int], int]] = []

    for members in _adsorbate_fragment_slices(
        n_slab=n_slab, n_core=n_core, fragment_lengths=fragment_lengths
    ):
        if len(members) == 1:
            idpp_indices.append(members[0])
            continue
        if not _fragment_endpoint_distances_agree(
            reactant, product, members, tol=tol, mic=mic, n_slab=n_slab
        ):
            idpp_indices.extend(members)
            continue
        anchor = _select_fragment_anchor(
            reactant, product, members, support, mic=mic, n_slab=n_slab
        )
        idpp_indices.append(anchor)
        rigid_specs.append((members, anchor))
        posed_atoms.update(members)

    # First interpolate support + anchors to obtain smooth anchor trajectories.
    _interpolate_band_subset(
        images,
        idpp_indices,
        method=method,
        mic=mic,
        linear_mic=linear_mic,
        n_slab=n_slab,
        fixed_global_indices=fixed_global_indices,
        agreed_bond_pairs=agreed_bond_pairs,
    )
    for members, anchor in rigid_specs:
        _place_rigid_fragment_about_anchor(
            images,
            members,
            anchor,
            reactant=r_pos,
            product=p_pos,
            n_slab=n_slab,
        )
    if method == "idpp" and rigid_specs:
        fixed_set = set(fixed_global_indices or ())
        rigid_edges: list[tuple[int, int]] = list(agreed_bond_pairs)
        for members, _anchor in rigid_specs:
            rigid_edges.extend(
                _minimally_rigid_scaffold_edges(
                    members, r_pos, atoms=reactant, n_slab=n_slab
                )
            )
        rigid_edges = [
            (a, b)
            for a, b in sorted(
                {(min(a, b), max(a, b)) for a, b in rigid_edges if a != b}
            )
            if not (a in fixed_set and b in fixed_set)
        ]
        work_cons: list[Any] = [
            *([] if not fixed_set else [FixAtoms(indices=sorted(fixed_set))]),
            *([] if not rigid_edges else [FixBondLengths(rigid_edges)]),
        ]
        work_imgs = [img.copy() for img in images]
        for w_img in work_imgs:
            w_img.set_constraint([c.copy() for c in work_cons])
        neb_refine = _ConstrainedNEB(work_imgs, method=DEFAULT_NEB_TANGENT_METHOD)
        idpp_interpolate(
            images=neb_refine,
            traj=None,
            log=None,
            mic=mic,
            fmax=_NEB_IDPP_REFINE_FMAX,
            steps=_NEB_IDPP_REFINE_STEPS,
        )
        fix_arr = np.asarray(sorted(fixed_set), dtype=int) if fixed_set else None
        for k in range(1, len(images) - 1):
            new_p = neb_refine.images[k].get_positions()
            if fix_arr is not None:
                new_p = new_p.copy()
                new_p[fix_arr] = r_pos[fix_arr]
            images[k].set_positions(new_p, apply_constraint=False)
    return posed_atoms


def _restore_agreed_fixbondlengths(
    images: list[Atoms],
    *,
    tol: float,
    mic: bool,
    com_mic: bool | None = None,
    exclude_atoms: set[int] | None = None,
    fixed_atoms: set[int] | None = None,
    n_slab: int = 0,
    n_core: int = 0,
) -> None:
    """Rigidly slerp agreed ``FixBondLengths`` components (about binding anchor if supported)."""
    if len(images) < 3:
        return
    reactant_atoms, product_atoms = images[0], images[-1]
    edges = _agreed_fixbondlengths_pairs(
        reactant_atoms,
        product_atoms,
        tol=tol,
        mic=mic,
        exclude_atoms=exclude_atoms,
        fixed_atoms=fixed_atoms,
    )
    if not edges:
        return
    reactant, product = reactant_atoms.get_positions(), product_atoms.get_positions()
    skip = exclude_atoms or set()
    fixed_set = set(fixed_atoms) if fixed_atoms else set()
    components = [
        sorted(members)
        for members in union_find_components_from_edges(edges).values()
        if len(members) >= 2
    ]
    support = _support_indices_for_anchor(n_slab=n_slab, n_core=n_core)
    for members in components:
        if any(m in skip for m in members):
            continue
        fixed_in_comp = [m for m in members if m in fixed_set]
        if len(fixed_in_comp) >= 2:
            # Component is already pinned by multiple fixed atoms; leave it untouched.
            continue
        if len(fixed_in_comp) == 1:
            _place_rigid_fragment_about_anchor(
                images,
                members,
                fixed_in_comp[0],
                reactant=reactant,
                product=product,
                n_slab=n_slab,
            )
            continue
        if support:
            anchor = _select_fragment_anchor(
                reactant_atoms, product_atoms, members, support, mic=mic, n_slab=n_slab
            )
            _place_rigid_fragment_about_anchor(
                images,
                members,
                anchor,
                reactant=reactant,
                product=product,
                n_slab=n_slab,
            )
            continue
        _slerp_rigid_fragment_about_com(
            images,
            np.asarray(members, dtype=int),
            reactant_pos=reactant,
            product_pos=product,
            mic=(mic if com_mic is None else bool(com_mic)),
            n_slab=n_slab,
        )
    if fixed_set:
        fix_arr = np.asarray(sorted(fixed_set), dtype=int)
        for img in images[1:-1]:
            pos = img.get_positions()
            pos[fix_arr] = reactant[fix_arr]
            img.set_positions(pos, apply_constraint=False)


def _warn_if_interpolated_bonds_stretch(
    images: list[Atoms],
    *,
    tol: float,
    mic: bool,
    verbosity: int = 1,
) -> None:
    """Diagnostic: warn if interior images stretch any ``FixBondLengths`` pair."""
    if len(images) < 3:
        return
    bond_pairs = extract_fixbondlengths_pairs(images[0])
    if not bond_pairs:
        return
    reactant, product = images[0], images[-1]
    for a, b in bond_pairs:
        ref = max(
            float(reactant.get_distance(a, b, mic=mic)),
            float(product.get_distance(a, b, mic=mic)),
        )
        for img in images[1:-1]:
            d = float(img.get_distance(a, b, mic=mic))
            if abs(d - ref) > tol:
                log_warning_v(
                    logger,
                    "Post-interpolation FixBondLengths pair (%d, %d) stretched to "
                    "%.3f A (endpoint %.3f A, tol %.3f A) in an interior NEB image",
                    a,
                    b,
                    d,
                    ref,
                    tol,
                    verbosity=verbosity,
                )
                break


def _project_idpp_steric_clashes(
    images: list[Atoms],
    dims: tuple[int, int, list[int] | None],
    mic: bool,
    fixed_interp_indices: set[int],
    agreed_bonds: list[tuple[int, int]],
    posed_atoms: set[int],
) -> None:
    """Relieve residual steric clashes on interior IDPP images while preserving rigid fragments."""
    n_slab, n_core, ads_frag_lengths = dims
    a1 = images[0]
    soft_blmin = build_blmin_from_zs(
        sorted({int(z) for z in a1.get_atomic_numbers()}),
        ratio=min(BLMIN_RATIO_DEFAULT, _IDPP_STERIC_CLASH_FACTOR),
    )
    mob_tags = np.arange(-1, -(len(a1) - n_slab) - 1, -1, dtype=int)
    rigid_merge_edges = list(agreed_bonds)
    if posed_atoms and ads_frag_lengths:
        for grp in _adsorbate_fragment_slices(
            n_slab=n_slab, n_core=n_core, fragment_lengths=ads_frag_lengths
        ):
            if len(grp) >= 2 and any(g in posed_atoms for g in grp):
                rigid_merge_edges.extend(
                    (grp[k_g], grp[k_g + 1]) for k_g in range(len(grp) - 1)
                )
    rigid_groups = (
        [
            sorted(m)
            for m in union_find_components_from_edges(rigid_merge_edges).values()
            if len(m) >= 2
        ]
        if rigid_merge_edges
        else []
    )
    for gid, grp in enumerate(rigid_groups, start=1):
        for g_atom in grp:
            if g_atom >= n_slab:
                mob_tags[g_atom - n_slab] = gid
    mob_mov_mask = np.array(
        [g_i not in fixed_interp_indices for g_i in range(n_slab, len(a1))], dtype=bool
    )
    if not bool(np.any(mob_mov_mask)):
        return
    mob_nums = a1.get_atomic_numbers()[n_slab:]
    pair_plan = _mobile_pair_index_plan(a1, n_slab=n_slab, include_slab=(n_slab > 0))
    for img in images[1:-1]:
        dists, ri, rj = _mobile_pair_distances_with_radii(
            img, n_slab=n_slab, mic=mic, include_slab=(n_slab > 0), plan=pair_plan
        )
        if dists.size > 0 and bool(
            np.any(dists < (ri + rj) * _IDPP_STERIC_CLASH_FACTOR)
        ):
            p_all = img.get_positions().copy()
            p_all[n_slab:] = project_steric_and_connectivity(
                p_all[n_slab:],
                mob_nums,
                soft_blmin,
                cell=img.get_cell(),
                pbc=_effective_mic_pbc(img, n_slab=n_slab),
                tags=mob_tags,
                use_tags=bool(rigid_groups),
                movable_mask=mob_mov_mask,
                slab=img[:n_slab] if n_slab > 0 else None,
                test_dist_to_slab=n_slab > 0,
                use_mic=mic,
                check_connectivity=False,
                max_steps=_IDPP_STERIC_PROJECT_MAX_STEPS,
                margin=_IDPP_OVERLAP_MARGIN_A,
            )
            img.set_positions(p_all, apply_constraint=False)


def _refine_neb_band_idpp(
    images: list[Atoms],
    method: str,
    mic_opts: tuple[bool, bool],
    dims: tuple[int, int | None, int | None, list[int] | None],
    fixed_interp_indices: set[int],
) -> None:
    """Run rigid-adsorbate/subset interpolation, linear bond restore, and IDPP steric projection."""
    mic, linear_seed_mic = mic_opts
    n_slab, n_core_mobile, n_adsorbate_mobile, ads_frag_lengths = dims
    a1_copy, a2_copy = images[0], images[-1]
    n_core, n_ads = int(n_core_mobile or 0), int(n_adsorbate_mobile or 0)
    use_rigid_pose = (
        bool(ads_frag_lengths)
        and n_core_mobile is not None
        and n_adsorbate_mobile is not None
        and n_slab + n_core + n_ads == len(a1_copy)
        and (n_slab > 0 or n_core > 0)
        and sum(int(x) for x in (ads_frag_lengths or ())) == n_ads
    )
    agreed_bonds = _agreed_fixbondlengths_pairs(
        a1_copy,
        a2_copy,
        tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
        mic=mic,
        fixed_atoms=fixed_interp_indices,
    )
    posed_atoms: set[int] = set()
    if use_rigid_pose and ads_frag_lengths is not None:
        posed_atoms = _apply_rigid_adsorbate_pose_interpolation(
            images,
            method=method,
            mic=mic,
            linear_mic=linear_seed_mic,
            n_slab=n_slab,
            n_core=n_core,
            fragment_lengths=list(ads_frag_lengths),
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            fixed_global_indices=fixed_interp_indices or None,
            agreed_bond_pairs=agreed_bonds,
        )
    else:
        _interpolate_band_subset(
            images,
            range(len(a1_copy)),
            method=method,
            mic=mic,
            linear_mic=linear_seed_mic,
            n_slab=n_slab,
            fixed_global_indices=fixed_interp_indices or None,
            agreed_bond_pairs=agreed_bonds,
        )

    norm_method = normalize_neb_interpolation_method(method)
    if norm_method == "linear" and len(images) > 2 and (n_slab > 0 or n_core > 0):
        _restore_agreed_fixbondlengths(
            images,
            tol=NEB_RIGID_FRAGMENT_TOLERANCE_A,
            mic=mic,
            com_mic=linear_seed_mic,
            exclude_atoms=posed_atoms or None,
            fixed_atoms=fixed_interp_indices or None,
            n_slab=n_slab,
            n_core=n_core,
        )
    elif norm_method == "idpp" and len(images) > 2 and len(a1_copy) > n_slab:
        _project_idpp_steric_clashes(
            images,
            (n_slab, n_core, ads_frag_lengths),
            mic,
            fixed_interp_indices,
            agreed_bonds,
            posed_atoms,
        )


def interpolate_path(
    atoms1: Atoms,
    atoms2: Atoms,
    n_images: int | str = 5,
    method: str = "idpp",
    mic: bool = False,
    *,
    align_endpoints: bool = True,
    perturb_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    system_type: SystemType | None = None,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    neb_surface_cell_remap: bool = True,
    neb_surface_max_lattice_shift: int = DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    neb_interpolation_bond_tolerance_a: float | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_symmetry_copies: bool = True,
    freeze_core_geometry: bool = False,
    verbosity: int = 1,
) -> list[Atoms]:
    """Interpolate a NEB band between two structures (including endpoints).

    When ``align_endpoints`` is True, aligns ``atoms2`` onto ``atoms1`` via
    :func:`~scgo.ts_search.neb_alignment.align_endpoints_for_interpolation` (surface PBC / discrete slab
    symmetries for slabs, Kabsch + spatial rematch for gas clusters; blockwise
    when slab/core/adsorbate counts sum to ``len(atoms1)``). Rigid adsorbate
    fragments with matching endpoint distances are pose-interpolated about
    their binding anchor before constrained IDPP refinement;
    ``neb_interpolation_bond_tolerance_a`` only controls the post-interpolation
    ``FixBondLengths`` stretch warning diagnostic.
    """
    validate_atoms(atoms1)
    validate_atoms(atoms2)
    _validate_neb_endpoint_species(
        atoms1, atoms2, require_same_order=(not align_endpoints)
    )

    a1_copy = copy_atoms(atoms1)
    a2_copy = copy_atoms(atoms2)

    surface_cell_remap = neb_surface_cell_remap
    if align_endpoints and system_type is not None:
        surface_cell_remap = (
            get_system_policy(system_type).neb_surface_cell_remap
            and neb_surface_cell_remap
        )

    method = normalize_neb_interpolation_method(method)
    moiety_breaks_mic = (
        align_endpoints_for_interpolation(
            a1_copy,
            a2_copy,
            n_slab=n_slab,
            n_core_mobile=n_core_mobile,
            n_adsorbate_mobile=n_adsorbate_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            surface_cell_remap=surface_cell_remap,
            neb_surface_max_lattice_shift=neb_surface_max_lattice_shift,
            connectivity_factor=connectivity_factor,
            allow_symmetry_copies=allow_symmetry_copies,
            freeze_core_geometry=freeze_core_geometry,
            align_fn=align_product_for_neb,
        )
        if align_endpoints
        else False
    )

    if not np.array_equal(a2_copy.numbers, a1_copy.numbers):
        raise SCGOValidationError(
            "Aligned product species do not match reactant species: "
            f"{a2_copy.get_chemical_symbols()} vs {a1_copy.get_chemical_symbols()}"
        )

    n_slab_i = int(n_slab)
    n_core_i = int(n_core_mobile) if n_core_mobile is not None else 0
    linear_seed_mic = False if moiety_breaks_mic else bool(mic)

    n_images_i, _k_unused, _steps_unused = resolve_neb_band_params(
        a1_copy,
        a2_copy,
        neb_n_images=n_images,
        neb_spring_constant=DEFAULT_NEB_SPRING_CONSTANT,
        neb_steps=100,
        system_type=system_type,
        n_slab=n_slab_i,
        mic=linear_seed_mic,
    )

    interiors = [copy_atoms(a1_copy) for _ in range(n_images_i)]
    for img in interiors:
        _clear_cached_energy_tags(img)
    images = [a1_copy, *interiors, a2_copy]

    raw_fixed_indices: set[int] = extract_fixatoms_indices(a1_copy)
    if n_slab_i > 0 and not raw_fixed_indices:
        raw_fixed_indices.update(range(min(n_slab_i, len(a1_copy))))
    pin_core = (
        freeze_core_geometry and n_core_i > 0 and n_slab_i + n_core_i <= len(a1_copy)
    )
    if pin_core:
        core_sl = slice(n_slab_i, n_slab_i + n_core_i)
        raw_fixed_indices.update(range(n_slab_i, n_slab_i + n_core_i))
        p_pin = a2_copy.get_positions().copy()
        core_ref = a1_copy.get_positions()[core_sl]
        if float(np.max(np.abs(p_pin[core_sl] - core_ref))) > FROZEN_CORE_SNAP_TOL_A:
            p_pin[core_sl] = core_ref
            a2_copy.set_positions(p_pin, apply_constraint=False)
            _clear_cached_energy_tags(a2_copy)

    r_all, p_all_ep = a1_copy.get_positions(), a2_copy.get_positions()
    fixed_interp_indices = {
        g_i
        for g_i in raw_fixed_indices
        if float(np.linalg.norm(p_all_ep[g_i] - r_all[g_i])) <= 1e-8
    }

    _refine_neb_band_idpp(
        images,
        method,
        (bool(mic), linear_seed_mic),
        (n_slab_i, n_core_mobile, n_adsorbate_mobile, adsorbate_fragment_lengths),
        fixed_interp_indices,
    )

    if perturb_sigma > 0.0:
        rng = np.random.default_rng() if rng is None else rng
        for img in images[1:-1]:
            disp = rng.normal(
                scale=float(perturb_sigma), size=img.get_positions().shape
            )
            fixed_mask = _fixed_atom_mask(img)
            if n_slab_i > 0:
                fixed_mask[: min(n_slab_i, len(img))] = True
            if pin_core:
                fixed_mask[n_slab_i : n_slab_i + n_core_i] = True
            disp[fixed_mask] = 0.0
            bond_pairs = extract_fixbondlengths_pairs(img)
            if bond_pairs:
                for members in union_find_components_from_edges(bond_pairs).values():
                    comp = sorted(members)
                    if any(bool(fixed_mask[m]) for m in comp):
                        disp[comp] = 0.0
                    else:
                        disp[comp] = disp[comp[0]]
            img.set_positions(img.get_positions() + disp, apply_constraint=False)

    if pin_core:
        ref_core_pos = a1_copy.get_positions()[n_slab_i : n_slab_i + n_core_i].copy()
        for img in images:
            pos = img.get_positions().copy()
            pos[n_slab_i : n_slab_i + n_core_i] = ref_core_pos
            img.set_positions(pos, apply_constraint=False)
            attach_core_fixatoms(img, n_slab=n_slab_i, n_core=n_core_i)

    if neb_interpolation_bond_tolerance_a is not None and len(images) > 2:
        _warn_if_interpolated_bonds_stretch(
            images,
            tol=float(neb_interpolation_bond_tolerance_a),
            mic=bool(mic),
            verbosity=verbosity,
        )

    return images


def _mobile_pair_index_plan(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    include_slab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute ``(pair_i, pair_j, r_i, r_j)`` for mobile (+ optional slab) pairs."""
    start = max(0, int(n_slab))
    n_tot = len(atoms)
    n_mob = max(0, n_tot - start)
    use_slab = bool(include_slab and start > 0 and n_mob >= 1)
    if n_mob < 2 and not use_slab:
        empty_i = np.empty(0, dtype=int)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_i, empty_f, empty_f
    all_radii = covalent_radii_array(atoms.get_chemical_symbols())
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    if n_mob >= 2:
        mi, mj = triu_indices_cached(n_mob)
        i_parts.append(mi + start)
        j_parts.append(mj + start)
    if use_slab:
        si, sm = np.meshgrid(
            np.arange(start, dtype=int),
            np.arange(start, n_tot, dtype=int),
            indexing="ij",
        )
        i_parts.append(si.ravel())
        j_parts.append(sm.ravel())
    pair_i = np.concatenate(i_parts)
    pair_j = np.concatenate(j_parts)
    return pair_i, pair_j, all_radii[pair_i], all_radii[pair_j]


def _mobile_pair_distances_with_radii(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    mic: bool = False,
    include_slab: bool = False,
    plan: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mobile pair distances (and optional slab-mobile pairs) with covalent radii."""
    pair_i, pair_j, ri, rj = (
        plan
        if plan is not None
        else _mobile_pair_index_plan(atoms, n_slab=n_slab, include_slab=include_slab)
    )
    if pair_i.size == 0:
        empty = np.empty(0, dtype=float)
        return empty, empty, empty
    pos = atoms.get_positions()
    dlt = pos[pair_j] - pos[pair_i]
    if mic and np.any(atoms.pbc):
        dlt, _ = find_mic_fast(
            dlt, _cell_array(atoms.cell), _effective_mic_pbc(atoms, n_slab=n_slab)
        )
    return np.linalg.norm(dlt, axis=1), ri, rj


def _endpoint_mobile_max_displacement(
    reactant: Atoms,
    product: Atoms,
    *,
    n_slab: int = 0,
    mic: bool = False,
    start_idx: int | None = None,
) -> float:
    """Max Cartesian displacement of mobile atoms between aligned endpoints."""
    i0 = max(0, int(n_slab if start_idx is None else start_idx))
    dlt = product.get_positions()[i0:] - reactant.get_positions()[i0:]
    if dlt.size == 0:
        return 0.0
    if mic and bool(np.any(reactant.pbc)):
        dlt, _ = find_mic_fast(
            dlt, _cell_array(reactant.cell), _effective_mic_pbc(reactant, n_slab=n_slab)
        )
    return float(np.linalg.norm(dlt, axis=1).max())


def neb_two_stage_barrier_floor(n_adsorbate_mobile: int | None) -> float:
    """Return initial interior-barrier floor (eV) required to run pre-climb Stage 1."""
    return (
        _NEB_TWO_STAGE_ADS_BARRIER_FLOOR_EV
        if (n_adsorbate_mobile is not None and int(n_adsorbate_mobile) > 0)
        else 0.0
    )


def interpolate_kwargs_from_neb_config(
    neb_cfg: NebRunConfig,
    *,
    rng: Any,
    verbosity: int,
) -> dict[str, Any]:
    """Build :func:`interpolate_path` keyword arguments from a :class:`~scgo.utils.ts_runner_kwargs.NebRunConfig`."""
    return {
        "n_images": neb_cfg.neb_n_images,
        "method": neb_cfg.neb_interpolation_method,
        "mic": neb_cfg.neb_interpolation_mic,
        "align_endpoints": neb_cfg.neb_align_endpoints,
        "perturb_sigma": neb_cfg.neb_perturb_sigma,
        "rng": rng,
        "system_type": neb_cfg.system_type,
        "n_slab": neb_cfg.n_slab,
        "n_core_mobile": neb_cfg.n_core_mobile,
        "n_adsorbate_mobile": neb_cfg.n_adsorbate_mobile,
        "adsorbate_fragment_lengths": neb_cfg.adsorbate_fragment_lengths,
        "neb_surface_cell_remap": neb_cfg.neb_surface_cell_remap,
        "neb_surface_max_lattice_shift": neb_cfg.neb_surface_max_lattice_shift,
        "neb_interpolation_bond_tolerance_a": neb_cfg.neb_interpolation_bond_tolerance_a,
        "connectivity_factor": neb_cfg.connectivity_factor,
        "allow_symmetry_copies": not bool(neb_cfg.freeze_core_geometry),
        "freeze_core_geometry": bool(neb_cfg.freeze_core_geometry),
        "verbosity": verbosity,
    }


def neb_uses_two_stage_climb(
    climb: bool,
    neb_steps: int,
    *,
    initial_energies: list[float] | np.ndarray | None = None,
    allow_two_stage: bool = True,
    min_interior_barrier: float = 1.0,
) -> bool:
    """True when CI-NEB should relax without climb first, then enable climb.

    Two-stage helps when the IDPP band already has a *robust* interior maximum
    (climb can otherwise pin to a terminus on a messy barrier). It *hurts*:

    - endpoint-max / barrierless IDPP bands (no-climb collapses the MEP);
    - soft adsorbate hops with a shallow interior max (no-climb also flattens
      them; seen on graphite OH pairs with ~0.9 eV IDPP barriers).

    Soft interior maxima (barrier ``< min_interior_barrier``) climb from step 0.
    """
    if not (bool(climb) and int(neb_steps) >= 4 and bool(allow_two_stage)):
        return False
    if initial_energies is None:
        return True
    e = np.asarray(initial_energies, dtype=float)
    if e.size < 3 or not np.all(np.isfinite(e)):
        return True
    max_idx = int(np.argmax(e))
    if max_idx in (0, len(e) - 1):
        return False
    barrier = float(e[max_idx] - min(float(e[0]), float(e[-1])))
    return barrier >= float(min_interior_barrier)


def neb_stage1_schedule(
    max_steps: int,
    fmax: float,
    *,
    backend: str = "ase",
) -> tuple[int, float]:
    """Return ``(stage1_max_steps, stage1_fmax)`` for pre-climb NEB Stage 1.

    Shared by ASE NEB (``backend="ase"``) and TorchSim batched FIRE NEB
    (``backend="torchsim"``).
    """
    steps_i = int(max_steps)
    fmax_f = float(fmax)
    if backend == "torchsim":
        stage1_cap = (
            max(1, min(_NEB_STAGE1_TORCHSIM_MAX_STEPS_CAP, steps_i // 4))
            if steps_i >= 8
            else max(1, steps_i // 2)
        )
        return stage1_cap, max(fmax_f, _NEB_STAGE1_TORCHSIM_MIN_FMAX)
    if backend == "ase":
        return max(1, steps_i // 2), max(fmax_f, _NEB_STAGE1_ASE_MIN_FMAX)
    raise SCGOValidationError(
        f"Unknown NEB backend {backend!r}; expected 'ase' or 'torchsim'."
    )


def neb_stage2_step_budget(neb_steps: int, stage1_steps: int) -> int:
    """Climb steps left after stage 1. Shared by the serial and parallel paths."""
    return max(1, int(neb_steps) - int(stage1_steps))


def mobile_chemical_symbols(atoms: Atoms, *, n_slab: int | None = 0) -> list[str]:
    """Return chemical symbols after the ``n_slab`` prefix (or all symbols if shorter)."""
    syms = atoms.get_chemical_symbols()
    slab_n = max(0, int(n_slab)) if n_slab is not None else 0
    return syms[slab_n:] if len(syms) > slab_n else syms


def support_reference_symbols(
    symbols: Sequence[str],
    *,
    n_slab: int,
    n_core: int,
    use_slab_when_no_core: bool = True,
) -> list[str]:
    """Return covalent-scale reference symbols for the core or supporting slab."""
    syms = list(symbols)
    n_s = max(0, int(n_slab))
    n_c = max(0, int(n_core))
    if n_c > 0 and len(syms) >= n_s + n_c:
        return syms[n_s : n_s + n_c]
    if use_slab_when_no_core and n_s > 0 and len(syms) >= n_s:
        return syms[:n_s]
    return syms[n_s:] if len(syms) > n_s else syms


def _cartesian_displacement_limit(symbols: Sequence[str], gate_limit_a: float) -> float:
    """Return the Cartesian endpoint-displacement ceiling for a symbol block."""
    return max(
        _NEB_CART_DISP_D_COV_MULT * mean_covalent_bond_length(symbols),
        _NEB_CART_DISP_GATE_MULT * float(gate_limit_a),
    )


def validate_initial_neb_path(
    images: list[Atoms],
    *,
    n_slab: int = 0,
    mic: bool = False,
    max_endpoint_mismatch: float | str | None = None,
    clash_distance: float = CLASH_HARD_CAP_FACTOR,
    min_endpoint_displacement: float | str | None = "auto",
    system_type: SystemType | None = None,
    n_core_mobile: int | None = None,
    ts_target_mode: str | None = None,
    freeze_core_geometry: bool = False,
    pair_ads_hop_max: float | str | None = None,
) -> None:
    """Reject degenerate/clashing/discontinuous IDPP bands before NEB."""
    reject_prefix = "Initial NEB path rejected (clashing/discontinuous interpolation): "
    if len(images) < 2:
        raise SCGOValidationError(f"{reject_prefix}fewer than 2 images")
    for idx_img, img in enumerate(images):
        if not np.all(np.isfinite(img.get_positions())):
            raise SCGOValidationError(
                "Initial NEB path rejected (non-finite positions): "
                f"image {idx_img} contains NaN or Inf coordinates"
            )
    i0 = max(0, int(n_slab))
    mob_syms = images[0].get_chemical_symbols()[i0:] if len(images[0]) > i0 else []
    disp_mic = band_uses_mic(mic, images[-1])
    max_disp = _endpoint_mobile_max_displacement(
        images[0], images[-1], n_slab=n_slab, mic=disp_mic
    )
    min_disp = (
        resolve_min_neb_endpoint_displacement(mob_syms)
        if (
            min_endpoint_displacement is None
            or is_auto_sentinel(min_endpoint_displacement)
        )
        else float(min_endpoint_displacement)
    )
    if max_disp < min_disp:
        raise SCGOValidationError(
            "Initial NEB path rejected (degenerate interpolation): "
            f"aligned endpoint mobile max displacement {max_disp:.3f} Å is below "
            f"{min_disp:.3f} Å; the endpoints are the same minimum up to "
            "permutation/symmetry and no transition path exists"
        )

    def _check_disp_ceiling(
        disp: float, symbols: Sequence[str], gate: float | None, label: str
    ) -> None:
        if gate is None:
            return
        limit = _cartesian_displacement_limit(symbols, gate)
        if disp > limit:
            raise SCGOValidationError(
                f"{reject_prefix}aligned endpoint {label} max displacement "
                f"{disp:.3f} Å exceeds cartesian limit {limit:.3f} Å"
            )

    eff_t_mode = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        param_name="ts_target_mode",
    )
    if (
        system_type in CLUSTER_ADSORBATE_SYSTEM_TYPES
        and n_core_mobile is not None
        and int(n_core_mobile) > 0
        and len(mob_syms) > int(n_core_mobile)
    ):
        n_c = int(n_core_mobile)
        core_syms, ads_syms = mob_syms[:n_c], mob_syms[n_c:]
        core_gate = resolve_max_endpoint_mismatch(
            max_endpoint_mismatch,
            system_type=system_type,
            symbols=core_syms,
            target_mode=eff_t_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
        )
        if core_gate is not None:
            _check_disp_ceiling(
                _endpoint_mobile_max_displacement(
                    images[0][: i0 + n_c],
                    images[-1][: i0 + n_c],
                    n_slab=n_slab,
                    mic=disp_mic,
                ),
                core_syms,
                core_gate,
                "core",
            )
        _, _, _, ads_hop_limit = resolve_pair_selection_gates(
            surface_aware=(system_type == "surface_cluster_adsorbate"),
            adsorbate_aware=True,
            target_mode=eff_t_mode,
            freeze_core_geometry=bool(freeze_core_geometry),
            core_symbols=core_syms,
            adsorbate_symbols=ads_syms,
            pair_ads_hop_max=pair_ads_hop_max,
        )
        if ads_hop_limit is not None:
            _check_disp_ceiling(
                _endpoint_mobile_max_displacement(
                    images[0],
                    images[-1],
                    n_slab=n_slab,
                    start_idx=i0 + n_c,
                    mic=disp_mic,
                ),
                ads_syms,
                ads_hop_limit,
                "adsorbate",
            )
    else:
        _check_disp_ceiling(
            max_disp,
            mob_syms,
            resolve_max_endpoint_mismatch(
                max_endpoint_mismatch,
                system_type=system_type,
                symbols=mob_syms,
                target_mode=eff_t_mode,
                freeze_core_geometry=bool(freeze_core_geometry),
            ),
            "mobile",
        )
    start_idx = 1 if len(images) > 2 else 0
    interiors = images[1:-1] if len(images) > 2 else images
    factor = float(clash_distance)
    pair_plan = _mobile_pair_index_plan(
        images[0], n_slab=n_slab, include_slab=(int(n_slab) > 0)
    )
    if pair_plan[0].size > 0:
        for i, img in enumerate(interiors, start=start_idx):
            dists, ri, rj = _mobile_pair_distances_with_radii(
                img, n_slab=n_slab, mic=bool(mic), plan=pair_plan
            )
            thresh = (ri + rj) * factor
            bad = dists < thresh
            if np.any(bad):
                k = int(np.flatnonzero(bad)[0])
                raise SCGOValidationError(
                    f"{reject_prefix}image {i} mobile pair {float(dists[k]):.3f} Å < "
                    f"{float(thresh[k]):.3f} Å "
                    f"(neb_prescreen_clash_distance={factor:.3f} x covalent sum)"
                )


def build_validated_neb_band_from_cfg(
    atom_i: Atoms,
    atom_j: Atoms,
    neb_cfg: NebRunConfig,
    *,
    rng: Any,
    verbosity: int,
    relaxer: Any | None = None,
    calculator: Any | None = None,
    prebuilt_band: Sequence[Atoms] | None = None,
    prepare_endpoints: bool = True,
    system_type_override: SystemType | None | _Unset = _UNSET,
    interpolate_fn: Callable[..., list[Atoms]] = interpolate_path,
    validate_path_fn: Callable[..., None] = validate_initial_neb_path,
) -> list[Atoms]:
    """Prepare endpoints, build (or constrain prebuilt) NEB band, and validate geometry."""
    eff_sys_type = (
        neb_cfg.system_type
        if isinstance(system_type_override, _Unset)
        else system_type_override
    )
    if prebuilt_band is not None:
        imgs = list(prebuilt_band)
        if imgs and imgs[-1].info.get("scgo_band_geom_verified"):
            return imgs
        react_ep, prod_ep = (
            prepare_neb_endpoints(atom_i, atom_j, neb_cfg)
            if prepare_endpoints
            else (atom_i, atom_j)
        )
        apply_endpoint_constraints_to_band(imgs, react_ep, prod_ep)
    else:
        if prepare_endpoints:
            react_ep, prod_ep = prepare_neb_endpoints(atom_i, atom_j, neb_cfg)
            react_ep, prod_ep = align_and_polish_frozen_core_pair(
                react_ep, prod_ep, neb_cfg, relaxer=relaxer, calculator=calculator
            )
        else:
            react_ep, prod_ep = atom_i, atom_j
        interp_kw = interpolate_kwargs_from_neb_config(
            neb_cfg, rng=rng, verbosity=verbosity
        )
        interp_kw["system_type"] = eff_sys_type
        imgs = interpolate_fn(react_ep, prod_ep, **interp_kw)
        if (
            imgs
            and "scgo_frozen_core_product_energy" in prod_ep.info
            and "scgo_frozen_core_product_energy" not in imgs[-1].info
        ):
            imgs[-1].info["scgo_frozen_core_product_energy"] = prod_ep.info[
                "scgo_frozen_core_product_energy"
            ]
    validate_path_fn(
        imgs,
        n_slab=neb_cfg.n_slab,
        mic=neb_cfg.neb_interpolation_mic,
        max_endpoint_mismatch=neb_cfg.max_endpoint_mismatch,
        clash_distance=neb_cfg.neb_prescreen_clash_distance,
        system_type=eff_sys_type,
        n_core_mobile=neb_cfg.n_core_mobile,
        ts_target_mode=neb_cfg.ts_target_mode,
        freeze_core_geometry=bool(neb_cfg.freeze_core_geometry),
        pair_ads_hop_max=neb_cfg.pair_ads_hop_max,
    )
    if imgs:
        imgs[-1].info["scgo_band_geom_verified"] = True
    return imgs


def should_prescreen_neb_energy_profile(
    max_endpoint_mismatch: float | str | None,
    min_saddle_prominence: float | None,
    neb_max_spurious_barrier: float | None,
) -> bool:
    """Return True when any pre-NEB energy-profile gate is enabled."""
    return (
        max_endpoint_mismatch is not None
        or min_saddle_prominence is not None
        or neb_max_spurious_barrier is not None
    )


def build_ts_torchsim_relaxer(
    *,
    torchsim_params: dict[str, Any] | None = None,
    neb_steps: int | str | None = None,
    parallel_neb_max_batch_atoms: int | None = None,
    neb_cfg: NebRunConfig | None = None,
    minima: Sequence[tuple[float, Atoms]] | None = None,
    relaxer_cls: Any | None = None,
) -> Any:
    """Build a ``TorchSimBatchRelaxer`` with resolved TS ``max_steps`` and atom budget."""
    raw_params = (
        torchsim_params
        if torchsim_params is not None
        else (neb_cfg.torchsim_params if neb_cfg is not None else None)
    )
    tp_clean = dict(raw_params or {})
    if is_auto_sentinel(tp_clean.get("max_steps")):
        resolved_steps: int | None = None
        if neb_steps is not None and not is_auto_sentinel(neb_steps):
            resolved_steps = int(neb_steps)
        elif neb_cfg is not None:
            sample_mob_syms = (
                minima[0][1].get_chemical_symbols()[max(0, int(neb_cfg.n_slab)) :]
                if minima
                else []
            )
            _def_imgs, _def_k, resolved_steps = resolve_neb_band_params_for_cfg(
                neb_cfg,
                mobile_symbols=sample_mob_syms,
            )
        if resolved_steps is not None:
            tp_clean["max_steps"] = int(resolved_steps)
    budget = (
        parallel_neb_max_batch_atoms
        if parallel_neb_max_batch_atoms is not None
        else (neb_cfg.parallel_neb_max_batch_atoms if neb_cfg is not None else None)
    )
    if budget is not None and int(budget) > 0:
        tp_clean.setdefault("expected_max_atoms", int(budget))
        tp_clean.setdefault("max_atoms_to_try", int(budget))
    cls = relaxer_cls if relaxer_cls is not None else _tsh.TorchSimBatchRelaxer
    return cls(**tp_clean)


def validate_initial_neb_energy_profile(
    energies: list[float] | np.ndarray,
    *,
    max_spurious_barrier: float | None = MAX_SPURIOUS_NEB_BARRIER_EV,
    reference_reactant_energy: float | None = None,
    reference_product_energy: float | None = None,
    max_endpoint_energy_drift: float = MAX_ENDPOINT_ENERGY_DRIFT_EV,
    min_saddle_prominence: float | None = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
) -> None:
    """Reject IDPP bands with absurd barriers, endpoint drift, or one-sided slides."""
    e = np.asarray(energies, dtype=float)
    if e.size < 3:
        return
    ep_prefix = "Initial NEB path rejected (energy profile): "
    if not np.all(np.isfinite(e)):
        raise SCGOValidationError(f"{ep_prefix}non-finite image energies")
    if max_spurious_barrier is not None:
        barrier = float(e.max() - min(float(e[0]), float(e[-1])))
        if barrier > float(max_spurious_barrier):
            raise SCGOValidationError(
                f"{ep_prefix}IDPP barrier {barrier:.3f} eV exceeds "
                f"neb_max_spurious_barrier={float(max_spurious_barrier):.3f} eV "
                "(likely discontinuous)"
            )
    drift_limit = float(max_endpoint_energy_drift)
    for ep_label, ep_val, ref_val in (
        ("reactant", e[0], reference_reactant_energy),
        ("product", e[-1], reference_product_energy),
    ):
        if ref_val is not None:
            drift = abs(float(ep_val) - float(ref_val))
            if drift > drift_limit:
                raise SCGOValidationError(
                    f"{ep_prefix}aligned {ep_label} energy drifted by {drift:.3f} eV "
                    f"(limit {drift_limit:.3f} eV)"
                )
    # One-sided slide prominence only applies when verified relaxed endpoint
    # reference energies are supplied (not direct calls on unrelaxed synthetic pairs).
    if (
        min_saddle_prominence is not None
        and reference_reactant_energy is not None
        and reference_product_energy is not None
    ):
        max_idx = int(np.argmax(e))
        if max_idx not in (0, len(e) - 1):
            prominence = float(e[max_idx] - max(float(e[0]), float(e[-1])))
            if prominence < float(min_saddle_prominence):
                raise SCGOValidationError(
                    f"{ep_prefix}interior max prominence {prominence:.3f} eV is below "
                    f"min_saddle_prominence={float(min_saddle_prominence):.3f} eV "
                    "(one-sided slide)"
                )


def _forces_from_relaxer(
    relaxer: Any,
    displaced: Sequence[Atoms],
) -> list[np.ndarray]:
    """Batched single-point raw PES forces via ``relaxer.relax_batch(..., steps=0)``."""
    if not displaced:
        return []
    clean: list[Atoms] = []
    for img in displaced:
        if img.constraints:
            c = img.copy()
            c.set_constraint([])
            clean.append(c)
        else:
            clean.append(img)
    with temporary_relaxer_preserve_frame(relaxer, True):
        batch = relaxer.relax_batch(clean, steps=0)
    out: list[np.ndarray] = []
    for _energy, evaluated in batch:
        forces = _extract_relaxed_forces(evaluated)
        if forces is None:
            raise SCGORuntimeError(
                "TorchSim single-point evaluation did not return forces."
            )
        out.append(forces)
    return out


def evaluate_neb_image_energies(images: Sequence[Atoms], relaxer: Any) -> list[float]:
    """Single-point energies for a NEB band via TorchSim ``relax_batch(steps=0)``.

    Attaches energy/forces onto each live image for later NEB force reuse.
    """
    batch = relaxer.relax_batch(list(images), steps=0)
    energies: list[float] = []
    for atoms, (energy, relaxed_atoms) in zip(images, batch, strict=True):
        attach_singlepoint_from_relax_output(
            atoms, energy, relaxed_atoms, require_forces=True
        )
        energies.append(float(energy))
    return energies


def evaluate_bands_single_point(
    bands: Sequence[Sequence[Atoms]],
    relaxer: Any,
) -> list[list[float]]:
    """Batched single-point energies across multiple NEB bands via ``relax_batch(steps=0)``."""
    if not bands:
        return []
    flat = [img for band in bands for img in band]
    if not flat:
        return [[] for _ in bands]
    flat_energies = evaluate_neb_image_energies(flat, relaxer)
    results: list[list[float]] = []
    offset = 0
    for band in bands:
        n = len(band)
        results.append([float(e) for e in flat_energies[offset : offset + n]])
        offset += n
    return results


def evaluate_neb_image_energies_ase(images: list[Atoms]) -> list[float]:
    """Single-point energies for a NEB band with ASE calculator-backed images."""
    return [float(img.get_potential_energy()) for img in images]


def idpp_band_optimization_priority(
    energies: list[float] | np.ndarray,
    *,
    min_saddle_prominence: float = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    robust_prominence: float = 0.35,
) -> tuple[int, float, float]:
    """Sort key for NEB attempt order (higher tier ``[0]``, then ascending ``[1], [2]``).

    Explicit 3-tier interior ranking over endpoint-max and sub-threshold bands:

    - Clear barriers (``prominence >= max(min_saddle_prominence, robust_prominence)``)
      use ``(3, prominence, barrier)`` so simpler elementary barriers run first.
    - Shallow barriers (``min_saddle_prominence <= prominence < robust_prominence``)
      use ``(2, -prominence, barrier)`` so they sort immediately after clear
      barriers and in *descending* prominence order (stronger shallow diffusion
      barriers outrank torsional noise), while still beating tier-1 endpoint-max
      slides.
    - Endpoint-max bands use ``(1, barrier, 0.0)``.
    - Sub-threshold / invalid bands use tier ``0``.
    """
    e = np.asarray(energies, dtype=float)
    if e.size < 3 or not np.all(np.isfinite(e)):
        return (0, 0.0, 0.0)
    max_idx = int(np.argmax(e))
    barrier = float(e[max_idx] - min(float(e[0]), float(e[-1])))
    if max_idx in (0, len(e) - 1):
        return (1, barrier, 0.0)
    prominence = float(e[max_idx] - max(float(e[0]), float(e[-1])))
    if prominence < float(min_saddle_prominence):
        return (0, prominence, barrier)
    robust_floor = max(float(min_saddle_prominence), float(robust_prominence))
    if prominence >= robust_floor:
        return (3, prominence, barrier)
    return (2, -prominence, barrier)


class _ConstrainedNEB(NEB):
    """ASE ``NEB`` subclass projecting total NEB forces through image constraints.

    Stock ASE ``NEB.get_forces()`` adds spring and climbing-image terms after
    per-image ``img.get_forces()`` without re-projecting through holonomic
    constraints (such as ``FixBondLengths`` on a rotating rigid adsorbate),
    leaving nonzero secant force components along frozen bonds that stall
    ``fmax`` convergence.
    """

    def get_forces(self) -> np.ndarray:
        forces = np.asarray(super().get_forces(), dtype=float)
        interior = self.images[1:-1]
        if not interior or not any(img.constraints for img in interior):
            return forces
        forces = forces.copy()
        n_atoms = len(self.images[0])
        for idx, img in enumerate(interior):
            if not img.constraints:
                continue
            sl = slice(idx * n_atoms, (idx + 1) * n_atoms)
            img_forces = forces[sl]
            for con in img.constraints:
                con.adjust_forces(img, img_forces)
            forces[sl] = img_forces
        return forces
