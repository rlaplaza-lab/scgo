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
from scgo.utils.validation import format_symbols_preview, validation_context_prefix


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
        raise SCGOValidationError(
            f"Mobile symbols mismatch. Expected: {format_symbols_preview(expected)}; "
            f"got: {format_symbols_preview(mobile)}."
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
    from scgo.cluster_adsorbate.validation import (
        validate_adsorbate_fragment_integrity,
    )
    from scgo.initialization.geometry_helpers import (
        format_clash_error,
        get_structure_diagnostics,
    )
    from scgo.surface.validation import (
        effective_deposit_validation_policy,
        layer_stacking_cutoff_from_template,
        not_connected_message,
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

    # Validate slab prefix and mobile symbol layout BEFORE point-group rewriting
    # so invalid layouts fail fast without mutating ``atoms`` in place.
    if policy.uses_surface and surface_config is not None:
        validate_surface_config_slab_prefix(atoms, surface_config)
    n_mobile_slab = (
        _n_slab_for_mobile(
            system_type=system_type,
            n_slab=n_slab,
            surface_config=surface_config,
        )
        if policy.uses_surface
        else 0
    )
    if policy.has_adsorbate and adsorbate_definition is not None:
        validate_mobile_symbols_match_adsorbate_definition(
            atoms, n_mobile_slab, adsorbate_definition
        )

    def _run_point_group_validation() -> None:
        # Lazy: validate -> analyze imports molsymm.
        from scgo.symmetry.validate import apply_point_group_validation

        apply_point_group_validation(
            atoms,
            system_type=system_type,
            n_slab=int(n_mobile_slab),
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
    min_dist_factor = (
        cluster_adsorbate_config.effective_min_distance_factor
        if cluster_adsorbate_config is not None
        else BLMIN_RATIO_DEFAULT
    )
    if policy.uses_surface and surface_config is not None:
        from scgo.utils.geometry_math import in_plane_pbc_mask

        template_slab = surface_config.slab
        atoms_for_surface = atoms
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
            n_slab_deposit = part.n_fixed
            if part.fixed_indices != tuple(range(part.n_fixed)):
                order = list(part.fixed_indices) + list(part.mobile_slab_indices)
                template_slab = surface_config.slab[order]
                n_s = len(surface_config.slab)
                pos_ax = atoms.get_positions()[:n_s, surface_config.surface_normal_axis]
                fixed_idx = np.asarray(part.fixed_indices, dtype=int)
                mob_idx = np.asarray(part.mobile_slab_indices, dtype=int)
                if len(fixed_idx) > 0 and len(mob_idx) > 0:
                    gap_reordered = float(
                        np.mean(pos_ax[part.n_fixed :])
                        - np.mean(pos_ax[: part.n_fixed])
                    )
                    gap_unreordered = float(
                        np.mean(pos_ax[mob_idx]) - np.mean(pos_ax[fixed_idx])
                    )
                    if gap_unreordered > gap_reordered + 1e-3:
                        atoms_for_surface = atoms[order + list(range(n_s, len(atoms)))]
        use_mic = resolve_physical_mic(
            system_type, surface_config, atoms=atoms_for_surface
        )

        def _mask_surface_pbc(struct: Atoms) -> Atoms:
            if not use_mic:
                return struct
            eff = in_plane_pbc_mask(
                struct.cell, struct.pbc, surface_config.surface_normal_axis
            )
            if np.array_equal(struct.pbc, eff):
                return struct
            masked = struct.copy()
            masked.set_pbc(eff)
            return masked

        if policy.needs_supported_deposit_validation or (
            policy.slab_is_search_target and n_slab_deposit is not None
        ):
            # For slab-as-search-target the mobile search region is
            # [n_fixed : total] (mobile top layers + adsorbate), so the deposit
            # boundary is the fixed prefix, NOT the total slab.
            n_slab_full = int(
                n_slab if n_slab is not None else len(surface_config.slab)
            )
            n_slab_eff = (
                int(n_slab_deposit)
                if (policy.slab_is_search_target and n_slab_deposit is not None)
                else n_slab_full
            )
            n_mobile_slab_search = max(0, n_slab_full - n_slab_eff)
            axis = surface_config.surface_normal_axis
            layer_thresh = surface_config.layer_cluster_threshold_ang
            frag_lengths = (
                list(adsorbate_definition.effective_fragment_lengths)
                if adsorbate_definition is not None
                else None
            )

            def _check_deposit(
                target: Atoms,
                prefix_len: int,
                *,
                n_core: int | None,
                frags: list[int] | None,
                stacking: float | None,
                allow_fragmentation_override: bool = False,
            ) -> None:
                eff_flags = effective_deposit_validation_policy(
                    flags, n_core_mobile=n_core, adsorbate_fragment_lengths=frags
                )
                if allow_fragmentation_override:
                    eff_flags = replace(eff_flags, allow_cluster_fragmentation=True)
                ok, msg = validate_supported_cluster_deposit(
                    target,
                    prefix_len,
                    surface_normal_axis=axis,
                    use_mic=use_mic,
                    min_distance_factor=min_dist_factor,
                    connectivity_factor=cf,
                    n_core_mobile=n_core,
                    adsorbate_fragment_lengths=frags,
                    validation=eff_flags,
                    slab_stacking_cutoff_a=stacking,
                    layer_cluster_threshold_ang=layer_thresh,
                )
                if not ok:
                    raise SCGOValidationError(msg)

            def _template_layer_stacking() -> float | None:
                return layer_stacking_cutoff_from_template(
                    template_slab,
                    n_slab_eff,
                    surface_normal_axis=axis,
                    connectivity_factor=cf,
                    use_mic=use_mic,
                    layer_cluster_threshold_ang=layer_thresh,
                )

            def _slab_vdw_cutoff(mob_syms: Sequence[str]) -> float | None:
                return resolve_slab_stacking_cutoff(
                    surface_config.slab,
                    surface_normal_axis=axis,
                    connectivity_factor=cf,
                    use_mic=use_mic,
                    mobile_symbols=mob_syms,
                    adsorption_height_min=surface_config.adsorption_height_min,
                    layer_cluster_threshold_ang=layer_thresh,
                )

            if (
                policy.slab_is_search_target
                and policy.has_adsorbate
                and n_mobile_slab_search > 0
                and n_slab_full < len(atoms)
            ):
                # Validate slab-as-search-target + adsorbate in two layers:
                # (1) mobile top slab layer(s) against frozen prefix, then
                # (2) adsorbate fragment(s) against the full slab.
                _check_deposit(
                    atoms[:n_slab_full],
                    n_slab_eff,
                    n_core=None,
                    frags=None,
                    stacking=_template_layer_stacking(),
                    allow_fragmentation_override=True,
                )
                _check_deposit(
                    atoms,
                    n_slab_full,
                    n_core=0,
                    frags=frag_lengths,
                    stacking=_slab_vdw_cutoff(
                        atoms.get_chemical_symbols()[n_slab_full:]
                    ),
                )
            else:
                n_core_for_deposit: int | None = (
                    n_mobile_slab_search + int(adsorbate_definition.n_core)
                    if adsorbate_definition is not None
                    else None
                )
                stacking_cutoff: float | None = None
                if n_mobile_slab_search > 0:
                    stacking_cutoff = _template_layer_stacking()
                elif n_slab_eff < len(atoms):
                    mobile_syms = atoms.get_chemical_symbols()[n_slab_eff:]
                    core_syms_for_vdw = (
                        mobile_syms[:n_core_for_deposit]
                        if n_core_for_deposit is not None and n_core_for_deposit > 0
                        else mobile_syms
                    )
                    stacking_cutoff = _slab_vdw_cutoff(core_syms_for_vdw)
                if (
                    policy.slab_is_search_target
                    and n_mobile_slab_search == 0
                    and n_slab_full >= 2
                ):
                    slab_slice = _mask_surface_pbc(atoms_for_surface[:n_slab_full])
                    slab_diag = get_structure_diagnostics(
                        slab_slice,
                        min_dist_factor,
                        cf,
                        use_mic=use_mic,
                        check_connectivity=False,
                        compute_gap=False,
                    )
                    if slab_diag.has_clashes:
                        raise SCGOValidationError(
                            format_clash_error(
                                slab_diag.clash_details,
                                min_dist_factor,
                                header=(
                                    f"Validation failed for {atoms_for_surface[:n_slab_full].get_chemical_formula()} "
                                    f"surface slab ({n_slab_full} atoms):"
                                ),
                            )
                        )
                _check_deposit(
                    atoms_for_surface,
                    n_slab_eff,
                    n_core=n_core_for_deposit,
                    frags=frag_lengths,
                    stacking=stacking_cutoff,
                    allow_fragmentation_override=(
                        policy.slab_is_search_target and n_mobile_slab_search > 0
                    ),
                )
        elif system_type == "surface" and len(atoms) >= 2:
            # Bare surface with all slab atoms fixed:
            # still enforce steric clash checks under in-plane MIC so fused slabs fail fast.
            diagnostics = get_structure_diagnostics(
                _mask_surface_pbc(atoms_for_surface),
                min_dist_factor,
                cf,
                use_mic=use_mic,
                check_connectivity=False,
                compute_gap=False,
            )
            if diagnostics.has_clashes:
                raise SCGOValidationError(
                    format_clash_error(
                        diagnostics.clash_details,
                        min_dist_factor,
                        header=(
                            f"Validation failed for {atoms.get_chemical_formula()} surface slab "
                            f"({len(atoms)} atoms):"
                        ),
                    )
                )
    else:
        # Non-surface (gas_cluster_adsorbate or bare gas_cluster). Rigid
        # adsorbate fragments get the same intra-fragment CLASH_HARD_CAP_FACTOR
        # exemption as surface deposits so short-bond species (N2, CO) pass at
        # elevated structure_min_distance_factor.
        gas_frag_lengths = (
            list(adsorbate_definition.effective_fragment_lengths)
            if (policy.has_adsorbate and adsorbate_definition is not None)
            else None
        )
        gas_dist_mat: np.ndarray | None = None
        if gas_frag_lengths and adsorbate_definition is not None:
            from scgo.initialization.atomic_radii import covalent_radii_array
            from scgo.initialization.geometry_helpers import find_connected_components
            from scgo.surface.validation import _check_mobile_self_clash
            from scgo.utils.geometry_math import pairwise_distances

            gas_radii = covalent_radii_array(atoms.get_chemical_symbols())
            gas_dist_mat = (
                pairwise_distances(atoms.get_positions(), use_mic=False)
                if len(atoms) >= 2
                else np.zeros((len(atoms), len(atoms)), dtype=float)
            )
            ok, err = _check_mobile_self_clash(
                gas_radii,
                d_mob=gas_dist_mat,
                min_distance_factor=min_dist_factor,
                n_core_eff=adsorbate_definition.n_core,
                adsorbate_fragment_lengths=gas_frag_lengths,
            )
            if not ok:
                raise SCGOValidationError(err)
            n_components = len(
                find_connected_components(
                    atoms, cf, False, dist=gas_dist_mat, radii=gas_radii
                )
            )
        else:
            diagnostics = get_structure_diagnostics(
                atoms,
                min_dist_factor,
                cf,
                use_mic=False,
                check_clashes=True,
                compute_gap=False,
            )
            if diagnostics.has_clashes:
                raise SCGOValidationError(
                    format_clash_error(
                        diagnostics.clash_details,
                        min_dist_factor,
                        header=(
                            f"Validation failed for {atoms.get_chemical_formula()} cluster "
                            f"({len(atoms)} atoms):"
                        ),
                    )
                )
            n_components = diagnostics.n_components
        if n_components != 1:
            raise SCGOValidationError(not_connected_message(n_components))

        if (
            policy.has_adsorbate
            and adsorbate_definition is not None
            and enforce_adsorbate_subgraph_integrity
        ):
            n_core_gas = adsorbate_definition.n_core
            ok, msg = validate_adsorbate_fragment_integrity(
                atoms,
                n_slab=0,
                n_core_mobile=n_core_gas,
                adsorbate_fragment_lengths=list(
                    adsorbate_definition.effective_fragment_lengths
                ),
                connectivity_factor=cf,
                use_mic=False,
                forbid_inter_fragment_bonds=n_core_gas > 0,
                precomputed_distances=(
                    gas_dist_mat[n_core_gas:, n_core_gas:]
                    if gas_dist_mat is not None
                    else None
                ),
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
