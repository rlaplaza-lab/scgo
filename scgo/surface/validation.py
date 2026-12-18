"""Geometric validation for slab + adsorbate (supported cluster) deposits."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable

import numpy as np
from ase import Atoms
from ase.geometry import wrap_positions
from scipy.spatial import cKDTree

from scgo.cluster_adsorbate.validation import validate_adsorbate_fragment_integrity
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import (
    covalent_surface_layer_thickness,
    get_covalent_radius,
    pair_vdw_threshold,
)
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import validate_connectivity_policy
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    format_connectivity_factor,
    normalize_connectivity_factor,
)
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.combine_atoms import (
    slab_surface_extreme,
    top_layer_indices,
)
from scgo.utils.geometry_math import in_plane_mic_distance_sq

_DISPERSION_STACKING_VDW_SCALE: float = 1.25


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
        ref_head, got_head = ref[:12], got[:12]
        raise SCGOValidationError(
            "Slab-first ordering contract violated: the first len(slab) atoms must "
            "match surface_config.slab chemical symbols in order (same count and "
            "sequence as the template slab). "
            f"Expected prefix (len {len(ref)}): {ref_head}{'...' if len(ref) > 12 else ''}; "
            f"got (len {len(got)}): {got_head}{'...' if len(got) > 12 else ''}."
        )


def validate_stored_slab_adsorbate_metadata(atoms: Atoms) -> None:
    """If GA slab metadata is present, verify the atom list still matches it.

    Older databases may only have ``n_slab_atoms`` / ``system_type`` without
    ``slab_chemical_symbols_json``; in that case only ``len(atoms) >= n_slab`` is checked.
    """
    if get_tag(atoms, "system_type") not in {
        "surface_cluster",
        "surface_cluster_adsorbate",
        "surface",
        "surface_adsorbate",
    }:
        return
    n_meta = int(get_tag(atoms, "n_slab_atoms", 0) or 0)
    if n_meta <= 0:
        raise SCGOValidationError(
            "surface_* structures require n_slab_atoms > 0 in metadata"
        )
    if len(atoms) < n_meta:
        raise SCGOValidationError(
            "Slab metadata expects at least "
            f"{n_meta} atoms (n_slab_atoms), got len(atoms)={len(atoms)}"
        )
    js = get_tag(atoms, "slab_chemical_symbols_json", None)
    if js is None:
        return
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
    st = get_tag(atoms, "system_type")
    if st not in {
        "gas_cluster_adsorbate",
        "surface_cluster_adsorbate",
        "surface_adsorbate",
    }:
        return
    n_core = int(get_tag(atoms, "n_core_atoms", 0) or 0)
    n_ads = int(get_tag(atoms, "n_adsorbate_fragment_atoms", 0) or 0)
    if n_core < 0 or n_ads < 0:
        raise SCGOValidationError(
            "Mobile partition metadata counts must be non-negative: "
            f"n_core_atoms={n_core}, n_adsorbate_fragment_atoms={n_ads}"
        )
    is_surface = st in {"surface_cluster_adsorbate", "surface_adsorbate"}
    n_slab_raw = get_tag(atoms, "n_slab_atoms", None)
    if n_slab_raw is not None and int(n_slab_raw) < 0:
        raise SCGOValidationError(
            f"n_slab_atoms must be non-negative in metadata (got {int(n_slab_raw)})"
        )
    if is_surface:
        n_slab = int(n_slab_raw or 0)
        if n_slab <= 0:
            raise SCGOValidationError(
                f"{st} structures require n_slab_atoms > 0 in metadata (got {n_slab})"
            )
        if len(atoms) < n_slab:
            raise SCGOValidationError(
                "Slab metadata expects at least "
                f"{n_slab} atoms (n_slab_atoms), got len(atoms)={len(atoms)}"
            )
    else:
        n_slab = 0
    if n_core == 0 and n_ads == 0:
        return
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
                f"{core_exp[:12]}{'...' if len(core_exp) > 12 else ''}; "
                f"got: {mobile[: min(12, n_core)]!r}."
            )
    ads_js = get_tag(atoms, "adsorbate_fragment_chemical_symbols_json", None)
    if ads_js is not None:
        ads_exp = _symbols_tag_list(ads_js)
        if mobile[n_core : n_core + n_ads] != ads_exp:
            raise SCGOValidationError(
                "Loaded structure disagrees with stored "
                "adsorbate_fragment_chemical_symbols_json for the mobile region."
            )


def _slab_surface_layer_indices(
    combined: Atoms,
    n_slab: int,
    *,
    surface_normal_axis: int,
    thickness: float | None = None,
) -> list[int]:
    """Indices of slab atoms within one covalent diameter of the top surface."""
    pos = combined.get_positions()
    if n_slab <= 0 or len(pos) == 0:
        return []
    if len(pos) < n_slab:
        raise SCGOValidationError(
            f"_slab_surface_layer_indices: n_slab={n_slab} exceeds len(combined)={len(pos)}"
        )
    if thickness is None:
        thickness = covalent_surface_layer_thickness(
            combined.get_chemical_symbols()[:n_slab]
        )
    return top_layer_indices(pos[:n_slab], surface_normal_axis, thickness=thickness)


def _mobile_indices_touch_slab(
    combined: Atoms,
    n_slab: int,
    mobile_global_indices: Iterable[int],
    *,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    surface_normal_axis: int,
    stacking_cutoff_a: float | None = None,
) -> tuple[bool, float]:
    """Whether any mobile atom contacts the slab top layer.

    Default contact is covalent (sum of radii × ``connectivity_factor``).
    When ``stacking_cutoff_a`` is set, a nearest-neighbor separation within
    that cutoff also counts — used for layered crystals whose template
    interlayer is itself non-covalent.

    Only slab atoms within one covalent diameter of the top surface count.
    A mobile atom touches the slab when any of those atoms lies inside that
    pair's bond threshold.

    Returns:
        ``(touches, min_cross_distance)``. The distance is the smallest
        mobile/slab-surface-layer separation, or ``inf`` when there is no pair.
    """
    symbols = combined.get_chemical_symbols()
    slab_indices = _slab_surface_layer_indices(
        combined,
        n_slab,
        surface_normal_axis=surface_normal_axis,
    )
    mobile_indices = [int(i) for i in mobile_global_indices]
    if not slab_indices or not mobile_indices:
        return False, float("inf")

    positions = combined.get_positions()
    mob_pos = positions[mobile_indices]
    slab_pos = positions[slab_indices]
    r_mobile = np.array(
        [get_covalent_radius(symbols[i]) for i in mobile_indices], dtype=float
    )
    r_slab = np.array(
        [get_covalent_radius(symbols[j]) for j in slab_indices], dtype=float
    )
    sym_mobile = [symbols[i] for i in mobile_indices]
    sym_slab = [symbols[j] for j in slab_indices]
    cf = normalize_connectivity_factor(connectivity_factor)
    stack_cut = (
        float(stacking_cutoff_a)
        if stacking_cutoff_a is not None and float(stacking_cutoff_a) > 0.0
        else None
    )

    # cKDTree over the top slab layer; wrap and expand by MIC images when needed.
    cell = np.asarray(combined.cell, dtype=float)
    pbc = np.asarray(combined.pbc, dtype=bool)
    effective_pbc = pbc & (np.linalg.norm(cell, axis=1) > 1e-12)
    if use_mic and bool(effective_pbc.any()):
        work_cell = cell.copy()
        pbc_axes = [k for k in range(3) if effective_pbc[k]]
        if len(pbc_axes) == 2:
            from scgo.utils.geometry_math import gauss_reduce_2d_vectors

            red_vecs, _ = gauss_reduce_2d_vectors(work_cell[pbc_axes])
            work_cell[pbc_axes[0]] = red_vecs[0]
            work_cell[pbc_axes[1]] = red_vecs[1]
        slab_query_pos = wrap_positions(slab_pos, work_cell, pbc=effective_pbc)
        mob_query_pos = wrap_positions(mob_pos, work_cell, pbc=effective_pbc)
        shifts = np.asarray(
            list(
                itertools.product(
                    *(range(-1, 2) if effective_pbc[k] else (0,) for k in range(3))
                )
            ),
            dtype=float,
        )
        disps = shifts @ work_cell
        slab_tree_pos = (slab_query_pos[None, :, :] + disps[:, None, :]).reshape(-1, 3)
        slab_tree_j = np.tile(np.arange(len(slab_query_pos), dtype=int), len(shifts))
    else:
        slab_tree_pos = slab_pos
        mob_query_pos = mob_pos
        slab_tree_j = np.arange(len(slab_pos), dtype=int)

    tree = cKDTree(slab_tree_pos)
    nearest, _nn = tree.query(mob_query_pos)
    nearest = np.atleast_1d(np.asarray(nearest, dtype=float))
    min_dist = float(np.min(nearest)) if len(nearest) else float("inf")
    pair_thresholds = bond_threshold_cross_matrix(
        r_mobile, sym_mobile, r_slab, sym_slab, cf
    )
    query_radii = (
        pair_thresholds.max(axis=1)
        if pair_thresholds.size
        else np.zeros(len(mobile_indices))
    )
    neighbors = tree.query_ball_point(mob_query_pos, r=query_radii)
    touched = False
    for i_local, neighs in enumerate(neighbors):
        if not neighs:
            continue
        neigh_arr = np.asarray(neighs, dtype=int)
        dists = np.linalg.norm(
            slab_tree_pos[neigh_arr] - mob_query_pos[i_local], axis=1
        )
        orig_j = slab_tree_j[neigh_arr]
        if np.any(dists <= pair_thresholds[i_local, orig_j]):
            touched = True
            break
    if not touched and stack_cut is not None and min_dist <= stack_cut:
        touched = True
    return touched, min_dist


def layer_stacking_cutoff_from_template(
    slab: Atoms,
    n_fixed: int,
    *,
    surface_normal_axis: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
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
    touches, min_d = _mobile_indices_touch_slab(
        slab,
        n_fixed,
        range(n_fixed, len(slab)),
        connectivity_factor=connectivity_factor,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
    )
    if touches or not np.isfinite(min_d) or min_d <= 0.0:
        return None
    symbols = slab.get_chemical_symbols()
    fixed_syms = set(symbols[:n_fixed])
    mobile_syms = set(symbols[n_fixed:])
    max_vdw_pair = max(
        pair_vdw_threshold(sa, sb, scale=_DISPERSION_STACKING_VDW_SCALE)
        for sa in fixed_syms
        for sb in mobile_syms
    )
    return float(max(max_vdw_pair, float(min_d) * 1.15))


def _adsorbate_subgroup_touches_slab(
    combined: Atoms,
    n_slab: int,
    subgroup_local_indices: list[int],
    *,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    surface_normal_axis: int,
    stacking_cutoff_a: float | None = None,
) -> bool:
    """True when any atom in a mobile subgroup touches the slab surface layer."""
    touches, _min_cross = _mobile_indices_touch_slab(
        combined,
        n_slab,
        (n_slab + int(local_i) for local_i in subgroup_local_indices),
        connectivity_factor=connectivity_factor,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
        stacking_cutoff_a=stacking_cutoff_a,
    )
    return touches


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


def _check_mobile_touches_slab(
    combined: Atoms,
    n_slab: int,
    *,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    surface_normal_axis: int = 2,
    stacking_cutoff_a: float | None = None,
) -> tuple[bool, str]:
    """True when a mobile atom is within bonding distance of the slab surface layer."""
    cf = normalize_connectivity_factor(connectivity_factor)
    touches, min_cross = _mobile_indices_touch_slab(
        combined,
        n_slab,
        range(n_slab, len(combined)),
        connectivity_factor=cf,
        use_mic=use_mic,
        surface_normal_axis=surface_normal_axis,
        stacking_cutoff_a=stacking_cutoff_a,
    )
    if not touches:
        extra = (
            f", stacking_cutoff={float(stacking_cutoff_a):.3f} Å"
            if stacking_cutoff_a is not None
            else ""
        )
        return (
            False,
            "No mobile-slab contact within connectivity distance "
            f"(min mobile-to-surface-layer distance={min_cross:.3f} Å, "
            f"connectivity_factor={format_connectivity_factor(cf)}{extra})",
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

    Mobile self-clashes are screened via
    :func:`~scgo.initialization.validate_cluster_structure` on the mobile slice,
    and severe mobile-vs-slab clashes are screened against a steric fusion floor
    ``min(min_distance_factor, 0.50)``. Optionally uses MIC for distances when
    ``use_mic`` is True (match
    :attr:`~scgo.surface.config.SurfaceSystemConfig.comparator_use_mic`).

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
    flags = validation if validation is not None else StructureValidationPolicy()
    binding_penetration_tolerance_a = flags.binding_penetration_tolerance_a
    allow_cluster_fragmentation = flags.allow_cluster_fragmentation
    allow_adsorbate_surface_detachment = flags.allow_adsorbate_surface_detachment
    enforce_adsorbate_subgraph_integrity = flags.enforce_adsorbate_subgraph_integrity
    n = len(combined)
    if n_slab <= 0 or n_slab > n:
        return False, f"Invalid n_slab={n_slab} for len(combined)={n}"
    if n_slab == n:
        return False, "No mobile atoms in combined structure"

    mobile = combined[n_slab:]
    n_ads = len(mobile)
    n_core_eff = int(n_ads if n_core_mobile is None else n_core_mobile)
    if n_core_eff < 0 or n_core_eff > n_ads:
        return False, f"Invalid n_core_mobile={n_core_mobile} for mobile len={n_ads}"

    ok, err = validate_cluster_structure(
        mobile,
        min_distance_factor,
        connectivity_factor,
        check_clashes=True,
        check_connectivity=False,
        use_mic=use_mic,
    )
    if not ok:
        return False, f"Mobile-region validation failed: {err}"

    slab = combined[:n_slab]
    slab_top = slab_surface_extreme(slab, surface_normal_axis)
    positions = combined.get_positions()
    ads_coords = positions[n_slab:]
    axis_coord = ads_coords[:, surface_normal_axis]

    # Local nearest-neighbor slab surface height z_local(x_i, y_i) + mobile-vs-slab steric clash check
    top_slab_idx = _slab_surface_layer_indices(
        combined, n_slab, surface_normal_axis=surface_normal_axis
    )
    cell_arr = np.asarray(combined.cell, dtype=float)
    pbc_arr = np.asarray(combined.pbc, dtype=bool)
    eff_pbc = pbc_arr & (np.linalg.norm(cell_arr, axis=1) > 1e-12)

    slab_pos = positions[:n_slab]
    d_xy_all_sq = in_plane_mic_distance_sq(
        ads_coords,
        slab_pos,
        cell=cell_arr if use_mic else None,
        pbc=eff_pbc if use_mic else None,
        surface_normal_axis=surface_normal_axis,
    )

    if top_slab_idx:
        d_xy_top = d_xy_all_sq[:, top_slab_idx]
        nearest_k = np.argmin(d_xy_top, axis=1)
        local_z = slab_pos[np.asarray(top_slab_idx)[nearest_k], surface_normal_axis]
    else:
        local_z = np.full(len(axis_coord), slab_top, dtype=float)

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

    if min_distance_factor > 0.0:
        all_syms = combined.get_chemical_symbols()
        r_mob = np.array(
            [get_covalent_radius(s) for s in all_syms[n_slab:]], dtype=float
        )
        r_slb = np.array(
            [get_covalent_radius(s) for s in all_syms[:n_slab]], dtype=float
        )
        dz_all = (
            ads_coords[:, None, surface_normal_axis]
            - slab_pos[None, :, surface_normal_axis]
        )
        if use_mic and eff_pbc[surface_normal_axis]:
            c_len = float(np.linalg.norm(cell_arr[surface_normal_axis]))
            if c_len > 1e-12:
                dz_all -= np.round(dz_all / c_len) * c_len
        d_3d_sq = d_xy_all_sq + dz_all * dz_all
        clash_factor = min(float(min_distance_factor), 0.50)
        min_allow_sq = ((r_mob[:, None] + r_slb[None, :]) * clash_factor) ** 2
        if bool(np.any(d_3d_sq < min_allow_sq)):
            return (
                False,
                "Mobile region clashes with slab atoms below steric fusion floor="
                f"{clash_factor}",
            )

    if enforce_adsorbate_subgraph_integrity and adsorbate_fragment_lengths:
        ok, msg = validate_adsorbate_fragment_integrity(
            combined,
            n_slab=n_slab,
            n_core_mobile=n_core_eff,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            connectivity_factor=connectivity_factor,
            use_mic=use_mic,
        )
        if not ok:
            return False, msg

    ok, msg = validate_connectivity_policy(
        combined,
        uses_surface=True,
        n_slab=n_slab,
        n_core_mobile=n_core_eff,
        connectivity_factor=connectivity_factor,
        use_mic=use_mic,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        surface_normal_axis=surface_normal_axis,
        slab_stacking_cutoff_a=slab_stacking_cutoff_a,
    )
    if not ok:
        return False, f"Mobile-region validation failed: {msg}"
    return True, ""
