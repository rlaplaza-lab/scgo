"""Structural validation gates for system types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    format_connectivity_factor,
    normalize_connectivity_factor,
)
from scgo.system_types.policy import (
    SystemType,
    get_system_policy,
    resolve_connectivity_factor,
    resolve_physical_mic,
)
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.validation import validation_context_prefix


def _not_connected_message(n_components: int) -> str:
    return (
        "Structure is not connected "
        f"(found {n_components} connected components; enable "
        "allow_cluster_fragmentation and/or allow_adsorbate_surface_detachment "
        "to permit splits)"
    )


def _n_slab_for_mobile(
    *,
    system_type: SystemType,
    n_slab: int | None,
    surface_config: SurfaceSystemConfig | None,
) -> int:
    """Resolve slab prefix length for mobile-region checks."""
    if n_slab is not None:
        return int(n_slab)
    if surface_config is not None and get_system_policy(system_type).uses_surface:
        return len(surface_config.slab)
    return 0


def validate_connectivity_policy(
    atoms: Atoms,
    *,
    uses_surface: bool,
    n_slab: int,
    n_core_mobile: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    surface_normal_axis: int = 2,
    slab_stacking_cutoff_a: float | None = None,
    layer_cluster_threshold_ang: float | str | None = "auto",
    precomputed_top_slab_idx: Sequence[int] | None = None,
    precomputed_cross_distances: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Single system-dependent connectivity gate (connected components + slab contact).

    Surface systems operate on the mobile slice ``atoms[n_slab:]`` and require every
    connected subgroup (classified as ``core`` / ``mixed`` / ``ads_only`` per
    ``n_core_mobile``) to touch the slab, honoring the fragmentation / detachment
    toggles. When ``slab_stacking_cutoff_a`` is set (layered-crystal templates),
    nearest-neighbor stacking against the frozen top layer also counts as contact.
    Non-surface systems operate on the whole structure and require exactly
    one connected component (core and adsorbate must be bonded). The
    ``allow_cluster_fragmentation`` / ``allow_adsorbate_surface_detachment`` toggles
    are surface-only and ignored on the non-surface path: a non-surface structure is
    always required to form a single connected component.

    Connected components are computed exactly once.
    """
    if uses_surface:
        return _validate_surface_connectivity_policy(
            atoms,
            n_slab=n_slab,
            n_core_mobile=n_core_mobile,
            connectivity_factor=connectivity_factor,
            use_mic=use_mic,
            allow_cluster_fragmentation=allow_cluster_fragmentation,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
            surface_normal_axis=surface_normal_axis,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            layer_cluster_threshold_ang=layer_cluster_threshold_ang,
            precomputed_top_slab_idx=precomputed_top_slab_idx,
            precomputed_cross_distances=precomputed_cross_distances,
        )
    return _validate_gas_connectivity_policy(atoms, connectivity_factor, use_mic)


def _validate_gas_connectivity_policy(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
) -> tuple[bool, str]:
    """Non-surface path: the whole structure must be one connected component."""
    from scgo.initialization.geometry_helpers import find_connected_components

    if len(atoms) == 0:
        return False, "Structure is empty"
    components = find_connected_components(atoms, connectivity_factor, use_mic)
    if len(components) != 1:
        return False, _not_connected_message(len(components))
    return True, ""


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
) -> tuple[bool, str]:
    """Surface path: connected subgroups, each touching the slab.

    The slab-contact helpers live in ``scgo.surface.validation``; keep this
    import inside the function. Hoisting it while that module top-imports
    ``validate_connectivity_policy`` from this package would recreate a cycle.
    """
    from scgo.initialization.atomic_radii import covalent_radii_array
    from scgo.initialization.geometry_helpers import find_connected_components
    from scgo.surface.validation import (
        _adsorbate_subgroup_touches_slab,
        _check_mobile_touches_slab,
        _classify_mobile_component,
    )
    from scgo.system_types.connectivity_factor import bond_threshold_cross_matrix

    n = len(atoms)
    if n_slab < 0 or n_slab > n:
        return False, f"Invalid n_slab={n_slab} for len(atoms)={n}"
    if n_slab == n:
        return False, "No mobile atoms in combined structure"

    mobile = atoms[n_slab:]
    n_ads = len(mobile)
    cf = normalize_connectivity_factor(connectivity_factor)

    d_top: np.ndarray | None = None
    pair_thresh_top: np.ndarray | None = None
    if precomputed_cross_distances is not None and precomputed_top_slab_idx is not None:
        top_idx = list(precomputed_top_slab_idx)
        if top_idx:
            syms = atoms.get_chemical_symbols()
            radii = covalent_radii_array(syms)
            top_arr = np.asarray(top_idx, dtype=int)
            d_top = precomputed_cross_distances[:, top_arr]
            pair_thresh_top = bond_threshold_cross_matrix(
                radii[n_slab:],
                syms[n_slab:],
                radii[top_arr],
                [syms[j] for j in top_idx],
                cf,
            )
        else:
            d_top = pair_thresh_top = np.empty((n_ads, 0), dtype=float)

    def _precomp_touches(
        d_mat: np.ndarray,
        t_mat: np.ndarray,
        rows: list[int] | slice,
        stack_cut: float | None,
    ) -> tuple[bool, float]:
        sub_d = d_mat[rows]
        if sub_d.size == 0:
            return False, float("inf")
        min_d = float(np.min(sub_d))
        ok = bool(np.any(sub_d <= t_mat[rows])) or (
            stack_cut is not None
            and float(stack_cut) > 0.0
            and min_d <= float(stack_cut)
        )
        return ok, min_d

    def _touches_all(stack_cut: float | None) -> tuple[bool, str]:
        if d_top is None or pair_thresh_top is None:
            return _check_mobile_touches_slab(
                atoms,
                n_slab,
                connectivity_factor=cf,
                use_mic=use_mic,
                surface_normal_axis=surface_normal_axis,
                stacking_cutoff_a=stack_cut,
                layer_cluster_threshold_ang=layer_cluster_threshold_ang,
            )
        ok, min_d = _precomp_touches(d_top, pair_thresh_top, slice(None), stack_cut)
        if ok:
            return True, ""
        extra = (
            f", stacking_cutoff={float(stack_cut):.3f} Å"
            if stack_cut is not None
            else ""
        )
        return (
            False,
            f"No mobile-slab contact within connectivity distance "
            f"(min mobile-to-surface-layer distance={min_d:.3f} Å, "
            f"connectivity_factor={format_connectivity_factor(cf)}{extra})",
        )

    def _touches_sub(subgroup: list[int], stack_cut: float | None) -> bool:
        if d_top is not None and pair_thresh_top is not None:
            return _precomp_touches(d_top, pair_thresh_top, subgroup, stack_cut)[0]
        return _adsorbate_subgroup_touches_slab(
            atoms,
            n_slab,
            subgroup,
            connectivity_factor=cf,
            use_mic=use_mic,
            surface_normal_axis=surface_normal_axis,
            stacking_cutoff_a=stack_cut,
            layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        )

    if n_ads < 2:
        return _touches_all(slab_stacking_cutoff_a)

    subgroups = list(find_connected_components(mobile, cf, use_mic).values())
    if not (allow_cluster_fragmentation or allow_adsorbate_surface_detachment):
        if len(subgroups) != 1:
            return False, _not_connected_message(len(subgroups))
        return _touches_all(slab_stacking_cutoff_a)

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
        if not _touches_sub(subgroup, sub_stack):
            return (
                False,
                "Every mobile subgroup must touch the slab "
                f"(subgroup size {len(subgroup)} has no slab contact within "
                f"connectivity_factor={format_connectivity_factor(cf)})",
            )
    return True, ""


def validate_mobile_symbols_match_adsorbate_definition(
    atoms: Atoms,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition,
) -> None:
    """Ensure ``atoms`` mobile slice matches ``core_symbols + adsorbate_symbols`` in order."""
    core_list = [str(s) for s in adsorbate_definition.core_symbols]
    ads_list = [str(s) for s in adsorbate_definition.adsorbate_symbols]
    expected = core_list + ads_list

    n = len(atoms)
    if n_slab < 0 or n_slab > n:
        raise SCGOValidationError(
            f"Invalid n_slab={n_slab} for len(atoms)={n} in mobile symbol validation."
        )

    mobile = atoms.get_chemical_symbols()[n_slab:]
    if len(mobile) != len(expected):
        raise SCGOValidationError(
            f"Mobile region length mismatch: len(mobile)={len(mobile)} vs expected={len(expected)}"
        )

    if mobile != expected:
        head_limit = 12
        expected_head = str(expected[:head_limit]) + (
            "..." if len(expected) > head_limit else ""
        )
        mobile_head = str(mobile[:head_limit]) + (
            "..." if len(mobile) > head_limit else ""
        )
        raise SCGOValidationError(
            f"Mobile symbols mismatch. Expected: {expected_head}; got: {mobile_head}."
        )


def validate_structure_for_system_type(
    atoms: Atoms,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    n_slab: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy | None = None,
    rewrite_point_group: bool = True,
) -> None:
    """Apply system-type-specific structural validation.

    When ``adsorbate_definition`` is set for a ``*_adsorbate`` system type, the
    mobile region must match ``core_symbols + adsorbate_symbols`` in order (after
    the slab prefix for surface systems).

    Args:
        atoms: The Atoms object to validate
        system_type: The system type
        surface_config: Surface configuration (for surface systems)
        n_slab: Number of slab atoms (for surface systems)
        adsorbate_definition: Adsorbate definition (for adsorbate systems)
        validation: Connectivity factor, fragmentation flags, penetration
            tolerance, and ``n_slab_deposit``. ``None`` uses the policy defaults.
            ``n_slab_deposit`` is the frozen-prefix length for slab-as-search-target
            deposit and connectivity checks. Tag partition and mobile-symbol
            matching still use ``n_slab`` (the full slab).
    """
    # Lazy on purpose: surface.validation top-imports validate_connectivity_policy
    # from this package; hoisting both sides would recreate a two-module cycle.
    from scgo.cluster_adsorbate.validation import (
        validate_adsorbate_fragment_integrity,
    )
    from scgo.initialization.geometry_helpers import get_structure_diagnostics
    from scgo.surface.validation import (
        layer_stacking_cutoff_from_template,
        resolve_slab_stacking_cutoff,
        validate_supported_cluster_deposit,
        validate_surface_config_slab_prefix,
    )

    if len(atoms) == 0:
        raise SCGOValidationError("Structure is empty")

    flags = validation if validation is not None else StructureValidationPolicy()
    connectivity_factor = flags.connectivity_factor
    cluster_adsorbate_config = flags.cluster_adsorbate_config
    enforce_adsorbate_subgraph_integrity = flags.enforce_adsorbate_subgraph_integrity
    n_slab_deposit = flags.n_slab_deposit

    policy = get_system_policy(system_type)
    if policy.uses_surface and surface_config is None:
        raise SCGOValidationError(
            "surface_config is required for surface system validation."
        )

    def _run_point_group_validation() -> None:
        # Lazy: validate → analyze imports molsymm.
        from scgo.symmetry.validate import apply_point_group_validation

        apply_point_group_validation(
            atoms,
            system_type=system_type,
            n_slab=int(
                _n_slab_for_mobile(
                    system_type=system_type,
                    n_slab=n_slab,
                    surface_config=surface_config,
                )
            ),
            adsorbate_definition=adsorbate_definition,
            validation=flags,
            rewrite=rewrite_point_group,
        )

    defer_point_group = flags.target_point_group is None or not rewrite_point_group
    if not defer_point_group:
        _run_point_group_validation()
    cf = resolve_connectivity_factor(
        connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        surface_config=surface_config,
    )
    if policy.uses_surface and surface_config is not None:
        if policy.requires_slab_prefix_validation:
            validate_surface_config_slab_prefix(atoms, surface_config)
        if (
            policy.slab_is_search_target
            and n_slab_deposit is None
            and len(atoms) >= len(surface_config.slab)
            and not surface_config.fix_all_slab_atoms
            and (
                surface_config.n_relax_top_slab_layers is not None
                or surface_config.n_fix_bottom_slab_layers is not None
            )
        ):
            from scgo.surface.partition import resolve_slab_search_partition

            part = resolve_slab_search_partition(surface_config)
            if part.fixed_indices == tuple(range(part.n_fixed)):
                n_slab_deposit = part.n_fixed
        if policy.needs_supported_deposit_validation or (
            policy.slab_is_search_target and n_slab_deposit is not None
        ):
            # For slab-as-search-target the mobile search region is
            # [n_fixed : total] (mobile top layers + adsorbate), so the deposit
            # boundary must be the fixed prefix, NOT the total slab. The total
            # slab is still the correct boundary for the slab-prefix structural
            # and tag-partition checks (handled elsewhere).
            n_slab_full = int(
                n_slab if n_slab is not None else len(surface_config.slab)
            )
            if policy.slab_is_search_target and n_slab_deposit is not None:
                n_slab_eff = int(n_slab_deposit)
                n_mobile_slab_search = max(0, n_slab_full - n_slab_eff)
            else:
                n_slab_eff = n_slab_full
                n_mobile_slab_search = 0
            use_mic = resolve_physical_mic(system_type, surface_config, atoms=atoms)
            layer_thresh = surface_config.layer_cluster_threshold_ang
            if adsorbate_definition is not None:
                n_core_for_deposit: int | None = n_mobile_slab_search + int(
                    adsorbate_definition.n_core
                )
            else:
                n_core_for_deposit = None
            if (
                policy.slab_is_search_target
                and policy.has_adsorbate
                and n_mobile_slab_search > 0
                and n_slab_full < len(atoms)
            ):
                # Validate slab-as-search-target + adsorbate in two physical
                # layers: (1) mobile top slab layer(s) against the frozen slab
                # prefix (interlayer vdW stacking for layered crystals, covalent
                # for metals), then (2) adsorbate fragment(s) against the full
                # slab including the relaxed top layer (penetration relative to
                # the actual top layer, fragment integrity, and species-aware
                # vdW or covalent adsorbate-to-surface contact).
                layer_stacking = layer_stacking_cutoff_from_template(
                    surface_config.slab,
                    n_slab_eff,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    connectivity_factor=cf,
                    use_mic=use_mic,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                ok, msg = validate_supported_cluster_deposit(
                    atoms[:n_slab_full],
                    n_slab_eff,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    use_mic=use_mic,
                    connectivity_factor=cf,
                    n_core_mobile=None,
                    adsorbate_fragment_lengths=None,
                    validation=flags,
                    slab_stacking_cutoff_a=layer_stacking,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                if not ok:
                    raise SCGOValidationError(msg)

                ads_syms = atoms.get_chemical_symbols()[n_slab_full:]
                ads_stacking = resolve_slab_stacking_cutoff(
                    surface_config.slab,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    connectivity_factor=cf,
                    use_mic=use_mic,
                    mobile_symbols=ads_syms,
                    adsorption_height_min=surface_config.adsorption_height_min,
                    adsorption_height_max=surface_config.adsorption_height_max,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                frag_lengths = (
                    list(adsorbate_definition.effective_fragment_lengths)
                    if adsorbate_definition is not None
                    else None
                )
                ads_flags = (
                    replace(flags, allow_adsorbate_surface_detachment=True)
                    if frag_lengths is not None and len(frag_lengths) > 1
                    else flags
                )
                ok, msg = validate_supported_cluster_deposit(
                    atoms,
                    n_slab_full,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    use_mic=use_mic,
                    connectivity_factor=cf,
                    n_core_mobile=0,
                    adsorbate_fragment_lengths=frag_lengths,
                    validation=ads_flags,
                    slab_stacking_cutoff_a=ads_stacking,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                if not ok:
                    raise SCGOValidationError(msg)
            else:
                stacking_cutoff: float | None = None
                if n_mobile_slab_search > 0:
                    stacking_cutoff = layer_stacking_cutoff_from_template(
                        surface_config.slab,
                        n_slab_eff,
                        surface_normal_axis=surface_config.surface_normal_axis,
                        connectivity_factor=cf,
                        use_mic=use_mic,
                        layer_cluster_threshold_ang=layer_thresh,
                    )
                elif n_slab_eff < len(atoms):
                    mobile_syms = atoms.get_chemical_symbols()[n_slab_eff:]
                    core_syms_for_vdw = (
                        mobile_syms[:n_core_for_deposit]
                        if n_core_for_deposit is not None and n_core_for_deposit > 0
                        else mobile_syms
                    )
                    stacking_cutoff = resolve_slab_stacking_cutoff(
                        surface_config.slab,
                        surface_normal_axis=surface_config.surface_normal_axis,
                        connectivity_factor=cf,
                        use_mic=use_mic,
                        mobile_symbols=core_syms_for_vdw,
                        adsorption_height_min=surface_config.adsorption_height_min,
                        adsorption_height_max=surface_config.adsorption_height_max,
                        layer_cluster_threshold_ang=layer_thresh,
                    )
                frag_lengths = (
                    list(adsorbate_definition.effective_fragment_lengths)
                    if adsorbate_definition is not None
                    else None
                )
                deposit_flags = (
                    replace(flags, allow_adsorbate_surface_detachment=True)
                    if (
                        policy.slab_is_search_target
                        and policy.has_adsorbate
                        and frag_lengths is not None
                        and len(frag_lengths) > 1
                    )
                    else flags
                )
                ok, msg = validate_supported_cluster_deposit(
                    atoms,
                    n_slab_eff,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    use_mic=use_mic,
                    connectivity_factor=cf,
                    n_core_mobile=n_core_for_deposit,
                    adsorbate_fragment_lengths=frag_lengths,
                    validation=deposit_flags,
                    slab_stacking_cutoff_a=stacking_cutoff,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                if not ok:
                    raise SCGOValidationError(msg)
        elif system_type == "surface" and len(atoms) >= 2:
            # Bare surface with all slab atoms fixed or non-prefix partition:
            # still enforce steric clash checks under MIC so fused slabs fail fast.
            use_mic = resolve_physical_mic(system_type, surface_config, atoms=atoms)
            diagnostics = get_structure_diagnostics(
                atoms,
                BLMIN_RATIO_DEFAULT,
                cf,
                use_mic=use_mic,
            )
            if diagnostics.has_clashes:
                raise SCGOValidationError(
                    f"Validation failed for {atoms.get_chemical_formula()} surface slab "
                    f"({len(atoms)} atoms):\n"
                    f"Atomic clashes detected with min_distance_factor={BLMIN_RATIO_DEFAULT}:\n"
                    f"  " + "\n  ".join(diagnostics.clash_details[:5])
                )
    else:
        # Non-surface (gas_cluster_adsorbate or bare gas_cluster). Compute the
        # distance matrix and connected components once for both clashes and
        # whole-region connectivity.
        diagnostics = get_structure_diagnostics(
            atoms,
            BLMIN_RATIO_DEFAULT,
            cf,
            use_mic=False,
        )
        if diagnostics.has_clashes:
            composition = atoms.get_chemical_formula()
            raise SCGOValidationError(
                f"Validation failed for {composition} cluster ({len(atoms)} atoms):\n"
                f"Atomic clashes detected with min_distance_factor={BLMIN_RATIO_DEFAULT}:\n"
                f"  " + "\n  ".join(diagnostics.clash_details[:5])
            )
        if diagnostics.n_components != 1:
            raise SCGOValidationError(_not_connected_message(diagnostics.n_components))

    if policy.has_adsorbate and adsorbate_definition is not None:
        if policy.uses_surface:
            n_mobile_slab = _n_slab_for_mobile(
                system_type=system_type,
                n_slab=n_slab,
                surface_config=surface_config,
            )
        else:
            n_mobile_slab = 0
        validate_mobile_symbols_match_adsorbate_definition(
            atoms, n_mobile_slab, adsorbate_definition
        )
        # Surface branch already applies fragment integrity in
        # validate_supported_cluster_deposit(...). Avoid duplicate errors.
        if enforce_adsorbate_subgraph_integrity and not policy.uses_surface:
            ok, msg = validate_adsorbate_fragment_integrity(
                atoms,
                n_slab=n_mobile_slab,
                n_core_mobile=adsorbate_definition.n_core,
                adsorbate_fragment_lengths=list(
                    adsorbate_definition.effective_fragment_lengths
                ),
                connectivity_factor=cf,
                use_mic=False,
            )
            if not ok:
                raise SCGOValidationError(msg)

    if defer_point_group:
        _run_point_group_validation()


def _validate_adsorbate_tag_partition(
    atoms: Atoms,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition,
) -> None:
    """Assert ``atoms.get_tags()`` matches the core/adsorbate fragment partition.

    The mobile region (``atoms[n_slab:]``) must be partitioned exactly as
    ``adsorbate_definition`` implies: the first ``len(core_symbols)`` atoms are
    one fragment (sharing a single tag), and each subsequent adsorbate fragment
    (of length ``adsorbate_fragment_lengths[k]``, or the whole adsorbate when
    lengths are absent) is one distinct fragment sharing a single, unique tag.
    Only the grouping/index alignment is checked, not the absolute tag values,
    so the check is robust to whatever slab/adsorbate tag convention the
    upstream builder used.
    """
    if n_slab < 0 or n_slab > len(atoms):
        raise SCGOValidationError(
            f"Invalid n_slab={n_slab} for len(atoms)={len(atoms)} "
            "in adsorbate tag partition validation."
        )
    n_core = adsorbate_definition.n_core
    frag_lengths = list(adsorbate_definition.effective_fragment_lengths)
    n_expected = n_slab + n_core + sum(frag_lengths)
    if len(atoms) != n_expected:
        raise SCGOValidationError(
            f"Adsorbate tag partition mismatch: structure has {len(atoms)} atoms "
            f"but core+adsorbate definition implies {n_expected} "
            f"(n_slab={n_slab}, n_core={n_core}, fragments={frag_lengths})."
        )
    mobile_tags = np.asarray(atoms.get_tags(), dtype=int)[n_slab:]
    offset = 0
    seen: set[int] = set()
    if n_core > 0:
        core_block = mobile_tags[:n_core]
        if int(np.unique(core_block).size) != 1:
            raise SCGOValidationError(
                "Adsorbate tag partition mismatch: core atoms must share a single tag."
            )
        seen.add(int(core_block[0]))
        offset = n_core
    for frag_idx, frag_len in enumerate(frag_lengths):
        frag = mobile_tags[offset : offset + int(frag_len)]
        if int(np.unique(frag).size) != 1:
            raise SCGOValidationError(
                f"Adsorbate tag partition mismatch: adsorbate fragment {frag_idx} "
                "atoms must share a single tag."
            )
        ftag = int(frag[0])
        if ftag in seen:
            raise SCGOValidationError(
                "Adsorbate tag partition mismatch: adsorbate fragment tag collides "
                f"with another fragment or the core (tag {ftag})."
            )
        seen.add(ftag)
        offset += int(frag_len)


def validate_minimum_structure(
    atoms: Atoms,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    n_slab: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy | None = None,
    rewrite_point_group: bool = True,
) -> None:
    """Shared structural gate for every global-optimization minimum.

    Thin wrapper around :func:`validate_structure_for_system_type` (same rule set
    for GO/TS callers) that also checks adsorbate tag partition when an
    adsorbate definition is present. Connectivity-factor precedence matches
    :func:`resolve_connectivity_factor`.

    Raises:
        SCGOValidationError: If the structure violates its system-type rules.
    """
    validate_structure_for_system_type(
        atoms,
        system_type=system_type,
        surface_config=surface_config,
        n_slab=n_slab,
        adsorbate_definition=adsorbate_definition,
        validation=validation,
        rewrite_point_group=rewrite_point_group,
    )

    if (
        get_system_policy(system_type).has_adsorbate
        and adsorbate_definition is not None
    ):
        n_slab_eff = _n_slab_for_mobile(
            system_type=system_type,
            n_slab=n_slab,
            surface_config=surface_config,
        )
        _validate_adsorbate_tag_partition(atoms, n_slab_eff, adsorbate_definition)


def _validate_input_adsorbate_fragments_connected(
    adsorbates: list[Atoms],
    *,
    context: str,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> None:
    """Ensure each provided input adsorbate fragment is internally connected."""
    from scgo.initialization.geometry_helpers import find_connected_components

    prefix = validation_context_prefix(context)
    factor = normalize_connectivity_factor(connectivity_factor)
    for idx, frag in enumerate(adsorbates):
        if len(frag) <= 1:
            continue
        components = find_connected_components(
            frag,
            connectivity_factor=factor,
            use_mic=False,
        )
        if len(components) > 1:
            raise SCGOValidationError(
                f"{prefix}adsorbates[{idx}] is disconnected under "
                f"connectivity_factor={format_connectivity_factor(factor)}. Provide a connected "
                "initial adsorbate geometry."
            )
