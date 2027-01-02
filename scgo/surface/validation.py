"""Geometric validation for slab + adsorbate (supported cluster) deposits."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import cast

import numpy as np
from ase import Atoms
from scipy.sparse.csgraph import connected_components

from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
from scgo.cluster_adsorbate.validation import validate_adsorbate_fragment_integrity
from scgo.constants import CLOSE_CONTACT_RADIUS_SCALE, DEFAULT_VDW_STACKING_SCALE
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import (
    covalent_radii_array,
    pair_vdw_threshold,
)
from scgo.initialization.geometry_helpers import find_connected_components
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import (
    resolve_layer_cluster_threshold,
    slab_exposed_top_layer_indices,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    clash_threshold_matrix,
    connectivity_factor_cache_key,
    effective_clash_factor,
    format_connectivity_factor,
    max_pair_bond_threshold,
    normalize_connectivity_factor,
)
from scgo.system_types.policy import SYSTEM_TYPE_POLICIES, SystemPolicy, SystemType
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.cache import BoundedLRUCache, atoms_geometry_cache_key
from scgo.utils.geometry_math import (
    in_plane_mic_distance_sq,
    in_plane_pbc_mask,
    mask_in_plane_pbc_copy,
    pairwise_distances,
)
from scgo.utils.validation import format_symbols_preview

_VDW_TEMPLATE_STRAIN_FACTOR: float = 1.15
_VDW_DOPED_SHEET_MAX_SPAN_A: float = 1.0
_VDW_DOPED_SHEET_MIN_FRAC: float = 0.75
_VDW_TMD_MAX_SPAN_A: float = 4.5
_VDW_TMD_MIN_CHALC_FRAC: float = 0.55
_VDW_TMD_MIN_METAL_FRAC: float = 0.20
_VDW_2D_SHEET_ELEMENTS: frozenset[str] = frozenset({"B", "C", "N"})
_VDW_2D_TMD_METALS: frozenset[str] = frozenset(
    {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W", "Re", "Pt", "Pd", "Sn"}
)
_VDW_2D_CHALCOGENS: frozenset[str] = frozenset({"S", "Se", "Te"})
_VDW_SLAB_CACHE: BoundedLRUCache[tuple, tuple[bool, float | None]] = BoundedLRUCache(
    maxsize=64
)
_LAYER_STACKING_CACHE: BoundedLRUCache[tuple, float | None] = BoundedLRUCache(
    maxsize=64
)


def clear_surface_validation_caches() -> None:
    """Clear cached vdW-slab and layer-stacking lookups."""
    _VDW_SLAB_CACHE.clear()
    _LAYER_STACKING_CACHE.clear()


def _symbols_tag_list(value: object) -> list[str]:
    """Normalize a chemical-symbols tag (JSON string or already-decoded list)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise SCGOValidationError(
                f"Invalid chemical-symbols tag JSON: {value!r}"
            ) from exc
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        raise SCGOValidationError(
            f"Chemical-symbols tag must be a list or JSON list, got {type(value)!r}"
        )
    return [str(x) for x in value]


def validate_surface_config_slab_prefix(
    atoms: Atoms, config: SurfaceSystemConfig
) -> None:
    """Ensure ``atoms`` satisfies the slab-first ordering contract for ``config``.

    Production workflows assume indices ``0 .. len(config.slab)-1`` are exactly the
    reference slab (same chemical symbols in the same order as ``config.slab``).
    :func:`~scgo.surface.constraints.attach_slab_constraints_from_surface_config` and surface GA rely on this.

    Raises:
        SCGOValidationError: If the structure is too short or the prefix does not
            match.
    """
    n = len(config.slab)
    if len(atoms) < n:
        raise SCGOValidationError(
            "Slab-first ordering: combined system must have at least "
            f"{n} atoms (slab size from surface_config.slab); got len(atoms)={len(atoms)}"
        )
    ref = config.slab.get_chemical_symbols()
    got = atoms.get_chemical_symbols()[:n]
    if got != ref:
        raise SCGOValidationError(
            "Slab-first ordering contract violated: the first len(slab) atoms must "
            "match surface_config.slab chemical symbols in order (same count and "
            "sequence as the template slab). "
            f"Expected prefix (len {len(ref)}): {format_symbols_preview(ref)}; "
            f"got (len {len(got)}): {format_symbols_preview(got)}."
        )


def _policy_from_tag(atoms: Atoms) -> SystemPolicy | None:
    st = get_tag(atoms, "system_type")
    return (
        SYSTEM_TYPE_POLICIES.get(cast(SystemType, st)) if isinstance(st, str) else None
    )


def _require_stored_n_slab(atoms: Atoms, policy: SystemPolicy) -> int:
    """Validate and return stored ``n_slab_atoms`` (0 for non-surface policies)."""
    n_slab_raw = get_tag(atoms, "n_slab_atoms", None)
    if n_slab_raw is not None and int(n_slab_raw) < 0:
        raise SCGOValidationError(
            f"n_slab_atoms must be non-negative in metadata (got {int(n_slab_raw)})"
        )
    if not policy.uses_surface:
        return 0
    n_slab = int(n_slab_raw or 0)
    if n_slab <= 0:
        raise SCGOValidationError(
            f"{policy.system_type} structures require n_slab_atoms > 0 in metadata "
            f"(got {n_slab})"
        )
    if len(atoms) < n_slab:
        raise SCGOValidationError(
            "Slab metadata expects at least "
            f"{n_slab} atoms (n_slab_atoms), got len(atoms)={len(atoms)}"
        )
    return n_slab


def validate_stored_slab_adsorbate_metadata(atoms: Atoms) -> None:
    """If GA slab metadata is present, verify the atom list still matches it."""
    policy = _policy_from_tag(atoms)
    if policy is None or not policy.uses_surface:
        return
    n_meta = _require_stored_n_slab(atoms, policy)
    js = get_tag(atoms, "slab_chemical_symbols_json", None)
    if js is None:
        raise SCGOValidationError(
            f"{policy.system_type} structures require slab_chemical_symbols_json "
            "in metadata."
        )
    expected = _symbols_tag_list(js)
    got = atoms.get_chemical_symbols()[:n_meta]
    if expected != got:
        raise SCGOValidationError(
            "Loaded structure disagrees with stored slab_chemical_symbols_json prefix; "
            "atom ordering may have been scrambled when reading/writing the file."
        )


def validate_stored_mobile_partition_metadata(atoms: Atoms) -> None:
    """If GA core/adsorbate metadata is present, verify the mobile region matches it.

    For ``surface_cluster_adsorbate``, the mobile region follows the slab prefix.
    For ``gas_cluster_adsorbate``, the full structure is mobile.
    """
    policy = _policy_from_tag(atoms)
    if policy is None or not policy.has_adsorbate:
        return
    n_core = int(get_tag(atoms, "n_core_atoms", 0) or 0)
    n_ads = int(get_tag(atoms, "n_adsorbate_fragment_atoms", 0) or 0)
    if n_core < 0 or n_ads <= 0:
        raise SCGOValidationError(
            f"{policy.system_type} structures require n_core_atoms >= 0 and "
            "n_adsorbate_fragment_atoms > 0 in metadata "
            f"(got n_core_atoms={n_core}, n_adsorbate_fragment_atoms={n_ads})"
        )
    n_slab = _require_stored_n_slab(atoms, policy)
    mobile = atoms.get_chemical_symbols()[n_slab:]
    if len(mobile) != n_core + n_ads:
        raise SCGOValidationError(
            "Mobile region length does not match n_core_atoms + "
            "n_adsorbate_fragment_atoms: "
            f"len(mobile)={len(mobile)}, n_core={n_core}, n_ads={n_ads}"
        )
    core_js = get_tag(atoms, "core_chemical_symbols_json", None)
    if core_js is not None:
        core_exp = _symbols_tag_list(core_js)
        if mobile[:n_core] != core_exp:
            raise SCGOValidationError(
                "Loaded structure disagrees with stored core_chemical_symbols_json for the "
                f"mobile region (after slab). Expected core prefix (len {n_core}): "
                f"{format_symbols_preview(core_exp)}; "
                f"got: {format_symbols_preview(mobile[:n_core])}."
            )
    ads_js = get_tag(atoms, "adsorbate_fragment_chemical_symbols_json", None)
    if ads_js is not None:
        ads_exp = _symbols_tag_list(ads_js)
        if mobile[n_core : n_core + n_ads] != ads_exp:
            raise SCGOValidationError(
                "Loaded structure disagrees with stored "
                "adsorbate_fragment_chemical_symbols_json for the mobile region."
            )


def _top_layer_contact_matrices(
    atoms: Atoms,
    n_slab: int,
    mobile_indices: Sequence[int],
    *,
    connectivity_factor: NormalizedConnectivityFactor,
    use_mic: bool,
    surface_normal_axis: int,
    layer_cluster_threshold_ang: float | str | None = "auto",
    precomputed_top_slab_idx: Sequence[int] | None = None,
    precomputed_cross_distances: np.ndarray | None = None,
    syms: Sequence[str] | None = None,
    radii: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(d_top, pair_thresh_top)`` between ``mobile_indices`` and exposed top slab atoms."""
    top_idx = (
        list(precomputed_top_slab_idx)
        if precomputed_top_slab_idx is not None
        else (
            slab_exposed_top_layer_indices(
                atoms[:n_slab],
                surface_normal_axis,
                threshold=layer_cluster_threshold_ang,
            )
            if 0 < n_slab <= len(atoms)
            else []
        )
    )
    n_mob = len(mobile_indices)
    if not top_idx or n_mob == 0:
        empty = np.empty((n_mob, 0), dtype=float)
        return empty, empty
    all_syms = atoms.get_chemical_symbols() if syms is None else syms
    all_radii = covalent_radii_array(all_syms) if radii is None else radii
    top_arr = np.asarray(top_idx, dtype=int)
    mob_arr = np.asarray(mobile_indices, dtype=int)
    if precomputed_cross_distances is not None:
        d_top = precomputed_cross_distances[:, top_arr]
    else:
        positions = atoms.get_positions()
        eff_pbc = (
            in_plane_pbc_mask(atoms.cell, atoms.pbc, surface_normal_axis)
            if use_mic
            else None
        )
        d_top = pairwise_distances(
            positions[mob_arr],
            positions[top_arr],
            cell=atoms.cell.array if use_mic else None,
            pbc=eff_pbc,
            use_mic=use_mic,
        )
    pair_thresh_top = bond_threshold_cross_matrix(
        all_radii[mob_arr],
        [all_syms[i] for i in mobile_indices],
        all_radii[top_arr],
        [all_syms[j] for j in top_idx],
        connectivity_factor,
    )
    return d_top, pair_thresh_top


def _contact_touches(
    d_sub: np.ndarray,
    thresh_sub: np.ndarray,
    stacking_cutoff_a: float | None,
) -> tuple[bool, float]:
    """Return ``(touches, min_dist)`` for a cross-distance submatrix vs thresholds."""
    if d_sub.size == 0:
        return False, float("inf")
    min_dist = float(np.min(d_sub))
    touched = bool(np.any(d_sub <= thresh_sub)) or (
        stacking_cutoff_a is not None
        and float(stacking_cutoff_a) > 0.0
        and min_dist <= float(stacking_cutoff_a)
    )
    return touched, min_dist


def _mobile_indices_touch_slab(
    combined: Atoms,
    n_slab: int,
    mobile_global_indices: Iterable[int],
    *,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    surface_normal_axis: int,
    stacking_cutoff_a: float | None = None,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> tuple[bool, float]:
    """Whether any mobile atom contacts the exposed top slab layer.

    Returns ``(touches, min_cross_distance)`` (``inf`` when there is no pair).
    """
    mobile_indices = [int(i) for i in mobile_global_indices]
    cf = normalize_connectivity_factor(connectivity_factor)
    d_top, pair_thresh_top = _top_layer_contact_matrices(
        combined,
        n_slab,
        mobile_indices,
        connectivity_factor=cf,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
    )
    return _contact_touches(d_top, pair_thresh_top, stacking_cutoff_a)


def _vdw_stacking_ceiling(
    syms_a: Iterable[str],
    syms_b: Iterable[str],
    *,
    interlayer_d: float | None = None,
) -> float:
    max_vdw_pair = max(
        pair_vdw_threshold(sa, sb, scale=DEFAULT_VDW_STACKING_SCALE)
        for sa in syms_a
        for sb in syms_b
    )
    if interlayer_d is not None and np.isfinite(interlayer_d) and interlayer_d > 0.0:
        return float(
            max(max_vdw_pair, float(interlayer_d) * _VDW_TEMPLATE_STRAIN_FACTOR)
        )
    return float(max_vdw_pair)


def layer_stacking_cutoff_from_template(
    slab: Atoms,
    n_fixed: int,
    *,
    surface_normal_axis: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> float | None:
    """Alvarez vdW dispersion stacking cutoff for layered crystals, or ``None``.

    If the template mobile layers already covalently touch the frozen prefix
    (metals), candidates keep the covalent gate and this returns ``None``.
    If they do not (vdW-layered crystals such as graphite or MoS2), the cutoff
    is derived from the experimental Alvarez van der Waals radii across the
    interface species (floored at ``1.15 * min_d`` for strained templates).
    """
    if n_fixed <= 0 or n_fixed >= len(slab):
        return None
    cf = normalize_connectivity_factor(connectivity_factor)
    resolved_thresh = resolve_layer_cluster_threshold(layer_cluster_threshold_ang)
    cache_key = (
        atoms_geometry_cache_key(slab),
        int(n_fixed),
        int(surface_normal_axis),
        connectivity_factor_cache_key(cf),
        bool(use_mic),
        resolved_thresh,
    )
    _sentinel = object()
    cached = _LAYER_STACKING_CACHE.get(cache_key, _sentinel)
    if cached is not _sentinel:
        return cached  # type: ignore[return-value]
    touches, min_d = _mobile_indices_touch_slab(
        slab,
        n_fixed,
        range(n_fixed, len(slab)),
        connectivity_factor=cf,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
        layer_cluster_threshold_ang=resolved_thresh,
    )
    if touches or not np.isfinite(min_d) or min_d <= 0.0:
        return _LAYER_STACKING_CACHE.put(cache_key, None)
    symbols = slab.get_chemical_symbols()
    result = _vdw_stacking_ceiling(
        set(symbols[:n_fixed]),
        set(symbols[n_fixed:]),
        interlayer_d=float(min_d),
    )
    return _LAYER_STACKING_CACHE.put(cache_key, result)


def _detect_vdw_layered_slab(
    slab: Atoms,
    *,
    surface_normal_axis: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
) -> tuple[bool, float | None]:
    """Return ``(is_vdw_slab, interlayer_min_dist)`` for ``slab`` (LRU-cached)."""
    n_slab = len(slab)
    if n_slab <= 1:
        return False, None

    cf = normalize_connectivity_factor(connectivity_factor)
    cache_key = (
        atoms_geometry_cache_key(slab),
        int(surface_normal_axis),
        connectivity_factor_cache_key(cf),
        bool(use_mic),
    )
    cached = _VDW_SLAB_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result: tuple[bool, float | None] = (False, None)
    in_plane_pbc = in_plane_pbc_mask(slab.cell, slab.pbc, surface_normal_axis)
    slab_for_cc, _ = mask_in_plane_pbc_copy(slab, surface_normal_axis, use_mic=use_mic)
    components = find_connected_components(
        slab_for_cc, connectivity_factor=cf, use_mic=use_mic
    )
    coords = slab.get_positions()[:, surface_normal_axis]
    if len(components) >= 2:
        comp_intervals = sorted(
            (
                (
                    float(np.min(coords[idxs])),
                    float(np.max(coords[idxs])),
                    idxs,
                )
                for idxs in components.values()
                if idxs
            ),
            key=lambda item: (item[0], item[1]),
        )
        bands: list[tuple[float, float, list[int]]] = []
        for z_lo, z_hi, idxs in comp_intervals:
            if bands and z_lo <= bands[-1][1] + 1e-6:
                prev_lo, prev_hi, prev_idxs = bands[-1]
                bands[-1] = (prev_lo, max(prev_hi, z_hi), prev_idxs + list(idxs))
            else:
                bands.append((z_lo, z_hi, list(idxs)))
        if len(bands) >= 2:
            top_band = bands[-1][2]
            below_idx = [i for _, _, b_idxs in bands[:-1] for i in b_idxs]
            # ``top_band`` and ``below_idx`` are disjoint connected components under
            # (cf, use_mic), so they already do not covalently touch; compute the
            # interlayer gap directly without reordering Atoms or rebuilding a KDTree.
            pos_all = slab.get_positions()
            d_inter = pairwise_distances(
                pos_all[top_band],
                pos_all[below_idx],
                cell=slab.cell.array if use_mic else None,
                pbc=in_plane_pbc if use_mic else None,
                use_mic=use_mic,
            )
            min_d = float(np.min(d_inter)) if d_inter.size else float("inf")
            if np.isfinite(min_d) and min_d > 0.0:
                result = (True, min_d)
            return _VDW_SLAB_CACHE.put(cache_key, result)

    # Monolayer 2D van der Waals sheets:
    # 1) Graphene, h-BN, or lightly doped graphene/h-BN (>= 75% B/C/N),
    # 2) Monolayer transition-metal dichalcogenides (MX2, e.g. MoS2/WS2/MoSe2/WSe2),
    #    keeping metallic monolayers (Au/Pt/Cu/...) on the covalent path.
    if n_slab >= 3:
        sym_list = slab.get_chemical_symbols()
        span = float(np.max(coords) - np.min(coords))
        if n_slab >= 4 and span <= _VDW_DOPED_SHEET_MAX_SPAN_A:
            bcn_count = sum(1 for s in sym_list if s in _VDW_2D_SHEET_ELEMENTS)
            if bcn_count / n_slab >= _VDW_DOPED_SHEET_MIN_FRAC:
                result = (True, None)
        if not result[0] and span <= _VDW_TMD_MAX_SPAN_A:
            chalc_count = sum(1 for s in sym_list if s in _VDW_2D_CHALCOGENS)
            metal_count = sum(1 for s in sym_list if s in _VDW_2D_TMD_METALS)
            if (
                chalc_count >= 2
                and metal_count >= 1
                and chalc_count / n_slab >= _VDW_TMD_MIN_CHALC_FRAC
                and metal_count / n_slab >= _VDW_TMD_MIN_METAL_FRAC
            ):
                result = (True, None)
    return _VDW_SLAB_CACHE.put(cache_key, result)


def resolve_slab_stacking_cutoff(
    slab: Atoms,
    *,
    surface_normal_axis: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    mobile_symbols: Iterable[str] | None = None,
    adsorption_height_min: float | None = None,
    is_vdw_layered: bool | None = None,
    vdw_interlayer_min_d: float | None = None,
    top_symbols: Iterable[str] | None = None,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> float | None:
    """Species-aware Alvarez vdW stacking cutoff for physisorbed/vdW-supported deposits.

    Returns ``None`` when standard covalent slab contact applies (metallic /
    covalent slabs without physisorbed height overrides). Returns a positive
    Alvarez vdW contact ceiling (Å) when either:

    1. The slab itself is vdW-layered (interlayer spacing exceeds covalent
       bonding, e.g. graphite/MoS2/h-BN, or a 2D graphene/h-BN monolayer), or
    2. Explicit ``adsorption_height_min`` exceeds the covalent bond ceiling
       between the top slab layer and ``mobile_symbols``.
    """
    n_slab = len(slab)
    if n_slab == 0:
        return None
    cf = normalize_connectivity_factor(connectivity_factor)
    if top_symbols is not None:
        top_sym_set = {str(s) for s in top_symbols}
    else:
        top_idx = slab_exposed_top_layer_indices(
            slab,
            surface_normal_axis,
            threshold=layer_cluster_threshold_ang,
        )
        if not top_idx:
            return None
        all_syms = slab.get_chemical_symbols()
        top_sym_set = {all_syms[i] for i in top_idx}
    mob_sym_set = (
        {str(s) for s in mobile_symbols}
        if mobile_symbols is not None
        else set(top_sym_set)
    )
    if not top_sym_set or not mob_sym_set:
        return None

    if is_vdw_layered is None:
        vdw_slab, interlayer_d = _detect_vdw_layered_slab(
            slab,
            surface_normal_axis=surface_normal_axis,
            connectivity_factor=cf,
            use_mic=use_mic,
        )
    else:
        vdw_slab = bool(is_vdw_layered)
        interlayer_d = vdw_interlayer_min_d

    explicit_physisorbed = False
    if not vdw_slab and adsorption_height_min is not None:
        max_cov_ceil = max_pair_bond_threshold(list(top_sym_set), list(mob_sym_set), cf)
        if float(adsorption_height_min) > max_cov_ceil:
            explicit_physisorbed = True

    if not vdw_slab and not explicit_physisorbed:
        return None

    return _vdw_stacking_ceiling(top_sym_set, mob_sym_set, interlayer_d=interlayer_d)


def not_connected_message(n_components: int) -> str:
    """Canonical error message when a structure splits into multiple components."""
    return (
        "Structure is not connected "
        f"(found {n_components} connected components; enable "
        "allow_cluster_fragmentation and/or allow_adsorbate_surface_detachment "
        "to permit splits)"
    )


def _effective_deposit_validation_policy(
    validation: StructureValidationPolicy | None,
    *,
    n_core_mobile: int | None,
    adsorbate_fragment_lengths: Sequence[int] | None,
) -> StructureValidationPolicy:
    """Return deposit policy, auto-enabling detachment for multi-fragment empty-core deposits."""
    flags = validation if validation is not None else StructureValidationPolicy()
    if (
        n_core_mobile == 0
        and adsorbate_fragment_lengths
        and len(adsorbate_fragment_lengths) > 1
        and not flags.allow_adsorbate_surface_detachment
    ):
        return replace(flags, allow_adsorbate_surface_detachment=True)
    return flags


def _classify_mobile_component(
    local_indices: list[int],
    n_core_mobile: int,
) -> str:
    """Classify a mobile connected component as ``core``, ``ads_only``, or ``mixed``."""
    has_core = any(int(i) < n_core_mobile for i in local_indices)
    has_ads = any(int(i) >= n_core_mobile for i in local_indices)
    if has_core and has_ads:
        return "mixed"
    if has_core:
        return "core"
    return "ads_only"


def _format_no_slab_contact_error(
    min_cross: float,
    cf: NormalizedConnectivityFactor,
    stacking_cutoff_a: float | None,
) -> str:
    extra = (
        f", stacking_cutoff={float(stacking_cutoff_a):.3f} Å"
        if stacking_cutoff_a is not None
        else ""
    )
    return (
        "No mobile-slab contact within connectivity distance "
        f"(min mobile-to-surface-layer distance={min_cross:.3f} Å, "
        f"connectivity_factor={format_connectivity_factor(cf)}{extra})"
    )


def _validate_surface_connectivity_policy(
    atoms: Atoms,
    *,
    n_slab: int,
    n_core_mobile: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    allow_cluster_fragmentation: bool,
    allow_adsorbate_surface_detachment: bool,
    surface_normal_axis: int,
    slab_stacking_cutoff_a: float | None = None,
    layer_cluster_threshold_ang: float | str | None = "auto",
    precomputed_top_slab_idx: Sequence[int] | None = None,
    precomputed_cross_distances: np.ndarray | None = None,
    precomputed_mobile_distances: np.ndarray | None = None,
    precomputed_symbols: Sequence[str] | None = None,
    precomputed_radii: np.ndarray | None = None,
    precomputed_bond_thresholds: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Surface connectivity gate: mobile connected subgroups, each touching the slab."""
    n = len(atoms)
    if n_slab < 0 or n_slab > n:
        return False, f"Invalid n_slab={n_slab} for len(atoms)={n}"
    if n_slab == n:
        return False, "No mobile atoms in combined structure"

    n_ads = n - n_slab
    cf = (
        connectivity_factor
        if isinstance(connectivity_factor, NormalizedConnectivityFactor)
        else normalize_connectivity_factor(connectivity_factor)
    )
    syms = (
        atoms.get_chemical_symbols()
        if precomputed_symbols is None
        else precomputed_symbols
    )
    radii = (
        covalent_radii_array(syms) if precomputed_radii is None else precomputed_radii
    )

    d_top, pair_thresh_top = _top_layer_contact_matrices(
        atoms,
        n_slab,
        range(n_slab, n),
        connectivity_factor=cf,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        precomputed_top_slab_idx=precomputed_top_slab_idx,
        precomputed_cross_distances=precomputed_cross_distances,
        syms=syms,
        radii=radii,
    )

    def _touches(
        subgroup: list[int] | None,
        stack_cut: float | None,
    ) -> tuple[bool, float]:
        rows: list[int] | slice = slice(None) if subgroup is None else subgroup
        return _contact_touches(d_top[rows], pair_thresh_top[rows], stack_cut)

    def _require_all_touch(stack_cut: float | None) -> tuple[bool, str]:
        ok, min_d = _touches(None, stack_cut)
        if ok:
            return True, ""
        return False, _format_no_slab_contact_error(min_d, cf, stack_cut)

    if n_ads < 2:
        return _require_all_touch(slab_stacking_cutoff_a)

    if precomputed_mobile_distances is not None:
        d_mob = precomputed_mobile_distances
    else:
        in_plane_pbc = in_plane_pbc_mask(atoms.cell, atoms.pbc, surface_normal_axis)
        d_mob = pairwise_distances(
            atoms.get_positions()[n_slab:],
            cell=atoms.cell.array if use_mic else None,
            pbc=in_plane_pbc if use_mic else None,
            use_mic=use_mic,
        )
    mob_syms = syms[n_slab:]
    mob_r = radii[n_slab:]
    bond_thresh_mob = (
        precomputed_bond_thresholds
        if precomputed_bond_thresholds is not None
        else bond_threshold_cross_matrix(mob_r, mob_syms, mob_r, mob_syms, cf)
    )
    n_comp, labels = connected_components(
        d_mob <= bond_thresh_mob, directed=False, return_labels=True
    )
    subgroups: list[list[int]] = [[] for _ in range(int(n_comp))]
    for idx_loc, lbl in enumerate(labels):
        subgroups[int(lbl)].append(idx_loc)
    if not (allow_cluster_fragmentation or allow_adsorbate_surface_detachment):
        if len(subgroups) != 1:
            return False, not_connected_message(len(subgroups))
        return _require_all_touch(slab_stacking_cutoff_a)

    core_like: list[list[int]] = []
    ads_only: list[list[int]] = []
    for subgroup in subgroups:
        (
            ads_only
            if _classify_mobile_component(subgroup, n_core_mobile) == "ads_only"
            else core_like
        ).append(subgroup)

    if (
        allow_cluster_fragmentation
        and not allow_adsorbate_surface_detachment
        and n_core_mobile > 0
        and ads_only
    ):
        return (
            False,
            "Detached adsorbate-only mobile subgroups are not allowed "
            "(set allow_adsorbate_surface_detachment=True to permit adsorbates "
            "on the slab without cluster contact)",
        )
    if (
        allow_adsorbate_surface_detachment
        and not allow_cluster_fragmentation
        and n_core_mobile > 0
        and len(core_like) != 1
    ):
        return (
            False,
            "Exactly one core-connected mobile component is required when "
            f"allow_cluster_fragmentation=False (found {len(core_like)} "
            "core/mixed components)",
        )

    for subgroup in subgroups:
        sub_stack = (
            None
            if (
                n_core_mobile > 0
                and _classify_mobile_component(subgroup, n_core_mobile) == "ads_only"
            )
            else slab_stacking_cutoff_a
        )
        ok, _min_d = _touches(subgroup, sub_stack)
        if not ok:
            return (
                False,
                "Every mobile subgroup must touch the slab "
                f"(subgroup size {len(subgroup)} has no slab contact within "
                f"connectivity_factor={format_connectivity_factor(cf)})",
            )
    return True, ""


def _check_mobile_self_clash(
    r_mob: np.ndarray,
    *,
    d_mob: np.ndarray,
    min_distance_factor: float,
    n_core_eff: int,
    adsorbate_fragment_lengths: Sequence[int] | None,
) -> tuple[bool, str]:
    """Screen mobile-region self-clashes (intra-fragment pairs use hard nuclear-fusion floor)."""
    n_ads = len(r_mob)
    if n_ads < 2:
        return True, ""
    req = clash_threshold_matrix(r_mob, min_distance_factor)
    if adsorbate_fragment_lengths:
        try:
            parsed = parse_positive_fragment_lengths(adsorbate_fragment_lengths)
        except SCGOValidationError as exc:
            return False, str(exc)
        if parsed:
            frag_sum = sum(parsed)
            if frag_sum != n_ads - n_core_eff:
                return (
                    False,
                    f"Mobile-region validation failed: adsorbate_fragment_lengths "
                    f"sum ({frag_sum}) != adsorbate atom count ({n_ads - n_core_eff})",
                )
            fusion_req = clash_threshold_matrix(r_mob, CLASH_HARD_CAP_FACTOR)
            offset = n_core_eff
            for frag_len in parsed:
                if frag_len >= 2:
                    sl = slice(offset, offset + frag_len)
                    req[sl, sl] = fusion_req[sl, sl]
                offset += frag_len
    np.fill_diagonal(req, 0.0)
    if bool(np.any(d_mob < req)):
        return (
            False,
            "Mobile-region validation failed: Atomic clashes detected with "
            f"min_distance_factor={min_distance_factor}",
        )
    return True, ""


def validate_supported_cluster_deposit(
    combined: Atoms,
    n_slab: int,
    *,
    surface_normal_axis: int,
    use_mic: bool = False,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    n_core_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    validation: StructureValidationPolicy | None = None,
    slab_stacking_cutoff_a: float | None = None,
    layer_cluster_threshold_ang: float | str | None = "auto",
    precomputed_top_slab_idx: Sequence[int] | None = None,
    skip_mobile_self_clash: bool = False,
) -> tuple[bool, str]:
    """Validate a combined slab + supported mobile cluster (full cluster, not the fragment only).

    The slice ``combined[n_slab:]`` is the **entire** supported mobile region: nanoparticle
    core plus any chemisorbed species. (This is not the same as
    ``adsorbate_definition['adsorbate_symbols']`` alone.)

    **Default** (both relaxation flags False): the mobile region must form one
    connected component (when ``len(mobile) >= 2``) and touch the slab.

    ``allow_cluster_fragmentation``: multiple core/mixed mobile subgroups are allowed;
    detached adsorbate-only subgroups are still rejected unless
    ``allow_adsorbate_surface_detachment`` is also True.

    ``allow_adsorbate_surface_detachment``: exactly one core/mixed subgroup is required
    when cluster fragmentation is disabled; additional adsorbate-only subgroups on the slab
    are allowed.

    **Both flags True**: any mobile split is allowed if every subgroup touches the slab.

    Mobile self-clashes are screened on the mobile slice at
    ``effective_clash_factor(min_distance_factor)`` (with intra-fragment pairs
    using the hard steric floor ``CLASH_HARD_CAP_FACTOR``), and severe
    mobile-vs-slab clashes are screened against a steric fusion floor
    ``min(effective_clash_factor(min_distance_factor), 0.50)``. Uses MIC for
    distances when ``use_mic``
    is True (following the slab's physical PBC via
    :func:`~scgo.system_types.resolve_physical_mic`).

    ``binding_penetration_tolerance_a`` guards against mobile atoms penetrating
    more than the tolerance below the local nearest-neighbor top-layer slab
    height ``local_z`` along the surface normal (falling back to ``slab_top``
    when the top layer is empty).

    Args:
        combined: Full system with slab atoms first, then the supported mobile cluster.
        n_slab: Number of slab atoms (prefix length).
        surface_normal_axis: Cartesian axis index for the surface normal.
        use_mic: Pass through to distance and connectivity checks when True.
        min_distance_factor: Mobile cluster self clash scale (initialization default).
        connectivity_factor: Bonding connectivity scale (initialization default).
        n_core_mobile: Atoms in the mobile slice belonging to the cluster core (prefix).
            When ``None``, all mobile atoms are treated as core (``surface_cluster``).
        adsorbate_fragment_lengths: Optional ordered lengths for adsorbate fragments
            within the mobile adsorbate suffix.
        validation: Fragmentation, detachment, fragment-integrity, and penetration
            flags. ``None`` uses the policy defaults. Penetration is how far (Å)
            mobile atoms may sit below the local top-layer slab support height.
        slab_stacking_cutoff_a: Optional nearest-neighbor cutoff (Å) that also
            counts as slab contact. Set from
            :func:`layer_stacking_cutoff_from_template` when the template
            itself is a van der Waals stack rather than a covalent multilayer.

    Returns:
        ``(True, "")`` if valid, else ``(False, message)``.
    """
    n = len(combined)
    if n_slab <= 0 or n_slab > n:
        return False, f"Invalid n_slab={n_slab} for len(combined)={n}"
    if n_slab == n:
        return False, "No mobile atoms in combined structure"

    n_ads = n - n_slab
    parsed_frags: list[int] | None = None
    if adsorbate_fragment_lengths:
        try:
            parsed_frags = parse_positive_fragment_lengths(adsorbate_fragment_lengths)
        except SCGOValidationError as exc:
            return False, str(exc)
    if n_core_mobile is None and parsed_frags:
        n_core_eff = n_ads - sum(parsed_frags)
    else:
        n_core_eff = int(n_ads if n_core_mobile is None else n_core_mobile)
    if n_core_eff < 0 or n_core_eff > n_ads:
        return False, f"Invalid n_core_mobile={n_core_mobile} for mobile len={n_ads}"

    flags = _effective_deposit_validation_policy(
        validation,
        n_core_mobile=n_core_eff,
        adsorbate_fragment_lengths=adsorbate_fragment_lengths,
    )
    binding_penetration_tolerance_a = flags.binding_penetration_tolerance_a
    allow_cluster_fragmentation = flags.allow_cluster_fragmentation
    allow_adsorbate_surface_detachment = flags.allow_adsorbate_surface_detachment
    enforce_adsorbate_subgraph_integrity = flags.enforce_adsorbate_subgraph_integrity

    cf = normalize_connectivity_factor(connectivity_factor)
    positions = combined.get_positions()
    slab_pos = positions[:n_slab]
    ads_coords = positions[n_slab:]
    cell_arr = np.asarray(combined.cell, dtype=float)
    eff_pbc = in_plane_pbc_mask(cell_arr, combined.pbc, surface_normal_axis)
    syms = combined.get_chemical_symbols()
    all_radii = covalent_radii_array(syms)
    r_mob = all_radii[n_slab:]
    r_slb = all_radii[:n_slab]
    d_mob = (
        pairwise_distances(
            ads_coords,
            cell=cell_arr if use_mic else None,
            pbc=eff_pbc if use_mic else None,
            use_mic=use_mic,
        )
        if n_ads >= 2
        else np.zeros((n_ads, n_ads), dtype=float)
    )

    if not skip_mobile_self_clash:
        ok, err = _check_mobile_self_clash(
            r_mob,
            d_mob=d_mob,
            min_distance_factor=min_distance_factor,
            n_core_eff=n_core_eff,
            adsorbate_fragment_lengths=parsed_frags,
        )
        if not ok:
            return False, err

    slab_top = float(np.max(slab_pos[:, surface_normal_axis]))
    axis_coord = ads_coords[:, surface_normal_axis]

    # Local nearest-neighbor slab surface height z_local(x_i, y_i) + mobile-vs-slab steric clash check
    top_slab_idx = (
        list(precomputed_top_slab_idx)
        if precomputed_top_slab_idx is not None
        else slab_exposed_top_layer_indices(
            combined[:n_slab],
            surface_normal_axis,
            threshold=layer_cluster_threshold_ang,
        )
    )

    if top_slab_idx:
        top_pos = slab_pos[np.asarray(top_slab_idx, dtype=int)]
        d_xy_top = in_plane_mic_distance_sq(
            ads_coords,
            top_pos,
            cell=cell_arr if use_mic else None,
            pbc=eff_pbc if use_mic else None,
            surface_normal_axis=surface_normal_axis,
        )
        nearest_k = np.argmin(d_xy_top, axis=1)
        local_z = top_pos[nearest_k, surface_normal_axis]
    else:
        local_z = np.full(n_ads, slab_top, dtype=float)

    penetration_margins = local_z - axis_coord
    if np.any(penetration_margins > binding_penetration_tolerance_a):
        worst_idx = int(np.argmax(penetration_margins))
        offending_coord = float(axis_coord[worst_idx])
        offending_local_z = float(local_z[worst_idx])
        worst_margin = float(penetration_margins[worst_idx])
        return (
            False,
            "Mobile region penetrates below local slab surface along surface normal "
            f"(atom coord={offending_coord:.3f} Å, local_z={offending_local_z:.3f} Å, "
            f"penetration={worst_margin:.3f} Å > tol={binding_penetration_tolerance_a:.3f} Å, "
            f"slab_top={slab_top:.3f} Å)",
        )

    clash_factor = min(
        effective_clash_factor(min_distance_factor), CLOSE_CONTACT_RADIUS_SCALE
    )
    d_3d = pairwise_distances(
        ads_coords,
        slab_pos,
        cell=cell_arr if use_mic else None,
        pbc=eff_pbc if use_mic else None,
        use_mic=use_mic,
    )
    min_allow = (r_mob[:, None] + r_slb[None, :]) * clash_factor
    if bool(np.any(d_3d < min_allow)):
        return (
            False,
            "Mobile region clashes with slab atoms below steric fusion floor="
            f"{clash_factor}",
        )

    mob_syms = syms[n_slab:]
    bond_thresh_mob = (
        bond_threshold_cross_matrix(r_mob, mob_syms, r_mob, mob_syms, cf)
        if n_ads >= 2
        else None
    )

    if enforce_adsorbate_subgraph_integrity and parsed_frags:
        ads_sub_dist = d_mob[n_core_eff:, n_core_eff:]
        ads_sub_thresh = (
            bond_thresh_mob[n_core_eff:, n_core_eff:]
            if bond_thresh_mob is not None
            else None
        )
        # Slab-supported adsorbates do not need to bond to one another even when
        # n_core_eff == 0 (surface_adsorbate); forbid inter-fragment fusion explicitly.
        ok, msg = validate_adsorbate_fragment_integrity(
            combined,
            n_slab=n_slab,
            n_core_mobile=n_core_eff,
            adsorbate_fragment_lengths=parsed_frags,
            connectivity_factor=cf,
            forbid_inter_fragment_bonds=True,
            use_mic=use_mic,
            pbc=eff_pbc,
            precomputed_distances=ads_sub_dist,
            precomputed_bond_thresholds=ads_sub_thresh,
        )
        if not ok:
            return False, msg

    ok, msg = _validate_surface_connectivity_policy(
        combined,
        n_slab=n_slab,
        n_core_mobile=n_core_eff,
        connectivity_factor=cf,
        use_mic=use_mic,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        surface_normal_axis=surface_normal_axis,
        slab_stacking_cutoff_a=slab_stacking_cutoff_a,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        precomputed_top_slab_idx=top_slab_idx,
        precomputed_cross_distances=d_3d,
        precomputed_mobile_distances=d_mob,
        precomputed_symbols=syms,
        precomputed_radii=all_radii,
        precomputed_bond_thresholds=bond_thresh_mob,
    )
    if not ok:
        return False, f"Mobile-region validation failed: {msg}"
    return True, ""
