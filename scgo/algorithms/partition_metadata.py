"""Core/adsorbate/slab partition metadata, constraint round-trip, and storage validation."""

from __future__ import annotations

import typing

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths

from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import resolve_slab_search_partition
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    StructureValidationPolicy,
    SystemType,
    get_system_policy,
    uses_surface,
    validate_composition_against_adsorbate,
    validate_minimum_structure,
)
from scgo.utils.helpers import (
    canonicalize_relaxed_for_storage,
    copy_atoms,
    normalize_atom_index,
)
from scgo.utils.validation import extract_fixatoms_indices


def _copy_adsorbate_fragment_template(
    fragment_template: AdsorbateFragmentInput | None,
) -> AdsorbateFragmentInput | None:
    """Clone an adsorbate fragment template without duplicating the caller state."""
    if isinstance(fragment_template, (list, tuple)):
        return [copy_atoms(frag) for frag in fragment_template]
    if fragment_template is not None:
        return copy_atoms(fragment_template)
    return None


def _require_fragment_lengths(
    adsorbate_definition: AdsorbateDefinition, n_ads: int
) -> list[int]:
    """Parse fragment lengths and require they sum to ``n_ads`` when adsorbate atoms exist."""
    if n_ads == 0:
        return []
    fragment_lengths = parse_positive_fragment_lengths(
        adsorbate_definition.effective_fragment_lengths
    )
    if sum(fragment_lengths) != n_ads:
        raise SCGOValidationError(
            "adsorbate_fragment_lengths sum "
            f"({sum(fragment_lengths)}) does not match adsorbate atom count "
            f"({n_ads})"
        )
    return fragment_lengths


def _resolve_validated_core_ads(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    context: str,
    allow_empty_core: bool = True,
    allow_empty_ads: bool = False,
) -> tuple[list[str], list[str], list[int]] | None:
    """Validate and unpack ``(core_symbols, ads_symbols, fragment_lengths)``."""
    if not get_system_policy(system_type).has_adsorbate or adsorbate_definition is None:
        return None
    core_list, ads_list = validate_composition_against_adsorbate(
        composition, adsorbate_definition, context=context
    )
    if not allow_empty_ads and len(ads_list) == 0:
        return None
    if not allow_empty_core and len(core_list) == 0:
        return None
    lengths = _require_fragment_lengths(adsorbate_definition, len(ads_list))
    return core_list, ads_list, lengths


def slab_ga_metadata_extras(
    surface_config: SurfaceSystemConfig | None, n_slab: int, system_type: SystemType
) -> dict[str, int | str | list[str]]:
    """Extra tags for slab+adsorbate GA (atom order: slab indices 0..n_slab-1)."""
    metadata: dict[str, int | str | list[str]] = {"system_type": system_type}
    if uses_surface(system_type) and surface_config is not None and n_slab > 0:
        metadata["n_slab_atoms"] = n_slab
        metadata["slab_chemical_symbols_json"] = list(
            surface_config.slab.get_chemical_symbols()
        )
        if get_system_policy(system_type).slab_is_search_target:
            part = resolve_slab_search_partition(surface_config)
            metadata["n_fixed_slab_atoms"] = part.n_fixed
            metadata["n_mobile_slab_atoms"] = part.n_mobile_slab
    return metadata


def adsorbate_partition_metadata(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
) -> dict[str, int | str | list[str] | list[int]]:
    """Store core vs adsorbate mobile prefix for has_adsorbate system types (GA DB round-trip)."""
    resolved = _resolve_validated_core_ads(
        system_type,
        composition,
        adsorbate_definition,
        context="adsorbate_partition_metadata",
        allow_empty_core=True,
        allow_empty_ads=True,
    )
    if resolved is None:
        return {}
    core_list, ads_list, fragment_lengths = resolved
    return {
        "n_core_atoms": len(core_list),
        "n_adsorbate_fragment_atoms": len(ads_list),
        "n_adsorbate_fragments": len(fragment_lengths),
        "core_chemical_symbols_json": list(core_list),
        "adsorbate_fragment_chemical_symbols_json": list(ads_list),
        "adsorbate_fragment_lengths_json": list(fragment_lengths),
    }


def ga_run_metadata_extras(
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None = None,
    fix_atoms_indices: list[int] | None = None,
    fix_bond_lengths_pairs: list[list[int]] | None = None,
) -> dict[str, int | str | list[str] | list[int] | list[list[int]]]:
    """Slab + optional core/adsorbate mobile partition for GA written structures."""
    out: dict[str, int | str | list[str] | list[int] | list[list[int]]] = {
        **slab_ga_metadata_extras(surface_config, n_slab, system_type),
        **adsorbate_partition_metadata(system_type, composition, adsorbate_definition),
    }
    if fix_atoms_indices is not None:
        out["fix_atoms_indices_json"] = [int(i) for i in fix_atoms_indices]
    if fix_bond_lengths_pairs is not None:
        out["fix_bond_lengths_pairs_json"] = [
            [int(a), int(b)] for a, b in fix_bond_lengths_pairs
        ]
    return out


def extract_constraint_index_lists(atoms: Atoms) -> dict[str, typing.Any]:
    """Extract FixAtoms indices and FixBondLengths pairs for DB round-trip."""
    n = len(atoms)
    if n == 0:
        return {"fix_atoms_indices": [], "fix_bond_lengths_pairs": []}
    fix_atoms = extract_fixatoms_indices(atoms)
    seen_pairs: set[tuple[int, int]] = set()
    bond_pairs: list[list[int]] = []
    for c in atoms.constraints:
        if isinstance(c, ASEFixBondLengths):
            for a, b in c.pairs:
                aa = normalize_atom_index(int(a), n, context="FixBondLengths")
                bb = normalize_atom_index(int(b), n, context="FixBondLengths")
                pair = (min(aa, bb), max(aa, bb))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    bond_pairs.append([pair[0], pair[1]])
    return {
        "fix_atoms_indices": sorted(fix_atoms),
        "fix_bond_lengths_pairs": bond_pairs,
    }


def _ordered_ase_constraints(constraints: list) -> list:
    """Order FixAtoms before FixBondLengths (ASE extxyz move_mask-safe)."""
    fix_atoms = [c for c in constraints if isinstance(c, ASEFixAtoms)]
    fix_bonds = [c for c in constraints if isinstance(c, ASEFixBondLengths)]
    others = [
        c for c in constraints if not isinstance(c, (ASEFixAtoms, ASEFixBondLengths))
    ]
    return [*fix_atoms, *fix_bonds, *others]


def reconstruct_constraints_from_index_lists(
    atoms: Atoms,
    *,
    fix_atoms_indices: list[int] | None = None,
    fix_bond_lengths_pairs: list[list[int]] | None = None,
) -> bool:
    """Reattach FixAtoms / FixBondLengths on *atoms* when missing (additive)."""
    existing = list(atoms.constraints)
    has_fix_atoms = any(isinstance(c, ASEFixAtoms) for c in existing)
    has_fix_bonds = any(isinstance(c, ASEFixBondLengths) for c in existing)
    new: list = list(existing)
    added = False
    if fix_atoms_indices and not has_fix_atoms:
        new.append(ASEFixAtoms(indices=list(fix_atoms_indices)))
        added = True
    if fix_bond_lengths_pairs and not has_fix_bonds:
        pairs = [tuple(int(x) for x in p) for p in fix_bond_lengths_pairs]
        new.append(ASEFixBondLengths(pairs))
        added = True
    ordered = _ordered_ase_constraints(new)
    order_changed = [type(c) for c in ordered] != [type(c) for c in existing]
    if added or order_changed:
        atoms.set_constraint(ordered)
        return True
    return False


def validate_structure_for_ga_storage(
    atoms: Atoms,
    *,
    surface_mode: bool,
    n_slab: int,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy | None = None,
    preserve_frame: bool = False,
) -> str | None:
    """Validate ``atoms`` in the GA database storage frame."""
    try:
        canonicalize_relaxed_for_storage(
            atoms,
            surface_mode=surface_mode,
            n_slab=n_slab,
            preserve_frame=preserve_frame,
        )
        validate_minimum_structure(
            atoms,
            system_type=system_type,
            surface_config=surface_config,
            n_slab=n_slab if surface_mode else None,
            adsorbate_definition=adsorbate_definition,
            validation=validation,
            rewrite_point_group=False,
        )
    except (ValueError, SCGOValidationError) as exc:
        return str(exc)
    return None


def core_adsorbate_partition_counts(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_empty_core: bool = False,
) -> tuple[int, int] | None:
    """(n_core, n_ads) for the mobile region, or None if not a two-block adsorbate run."""
    if not get_system_policy(system_type).has_adsorbate or adsorbate_definition is None:
        return None
    core_list, ads_list = validate_composition_against_adsorbate(
        composition,
        adsorbate_definition,
        context="core_adsorbate_partition_counts",
    )
    if len(ads_list) == 0:
        return None
    if len(core_list) == 0 and not allow_empty_core:
        return None
    return (len(core_list), len(ads_list))


def core_adsorbate_partition_details(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_empty_core: bool = False,
) -> tuple[int, list[int]] | None:
    """Mobile partition details as ``(n_core, ads_fragment_lengths)``."""
    resolved = _resolve_validated_core_ads(
        system_type,
        composition,
        adsorbate_definition,
        context="core_adsorbate_partition_counts",
        allow_empty_core=allow_empty_core,
        allow_empty_ads=False,
    )
    if resolved is None:
        return None
    core_list, _ads_list, lengths = resolved
    return (len(core_list), lengths)


def resolve_neb_mobile_dims(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple[int | None, int | None, list[int] | None]:
    """Raise-style NEB block dims: ``(n_core, n_ads, fragment_lengths)``."""
    resolved = _resolve_validated_core_ads(
        system_type,
        composition,
        adsorbate_definition,
        context="resolve_neb_mobile_dims",
        allow_empty_core=True,
        allow_empty_ads=False,
    )
    if resolved is None:
        return None, None, None
    core_list, ads_list, frag_lengths = resolved
    return len(core_list), len(ads_list), frag_lengths


def apply_mobile_core_ads_tags(
    atoms: Atoms, n_slab: int, n_core: int, ads_fragment_lengths: list[int]
) -> None:
    """Tag mobile atoms: core=0; adsorbate fragments get tags 1..N."""
    if n_slab < 0 or n_core < 0:
        raise SCGOValidationError(
            f"apply_mobile_core_ads_tags: n_slab={n_slab} and n_core={n_core} "
            "must be non-negative"
        )
    lengths = (
        parse_positive_fragment_lengths(ads_fragment_lengths)
        if ads_fragment_lengths
        else []
    )
    n = len(atoms)
    n_ads = sum(lengths)
    if n_slab + n_core + n_ads != n:
        raise SCGOValidationError(
            f"apply_mobile_core_ads_tags: len(atoms)={n}, n_slab={n_slab}, "
            f"n_core={n_core}, n_ads={n_ads} (must sum to len)"
        )
    tags: np.ndarray = np.zeros(n, dtype=int)
    offset = n_slab + n_core
    for frag_idx, frag_len in enumerate(lengths):
        next_offset = offset + frag_len
        tags[offset:next_offset] = frag_idx + 1
        offset = next_offset
    atoms.set_tags(tags)


def maybe_apply_mobile_core_ads_tags(
    atoms: Atoms,
    n_slab: int,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    system_type: SystemType,
) -> None:
    """Tag mobile core/adsorbate blocks when *system_type* carries an adsorbate partition."""
    part = core_adsorbate_partition_details(
        system_type,
        composition,
        adsorbate_definition,
        allow_empty_core=get_system_policy(system_type).has_adsorbate,
    )
    if part is None:
        return
    n_core, ads_fragment_lengths = part
    apply_mobile_core_ads_tags(atoms, n_slab, n_core, ads_fragment_lengths)
