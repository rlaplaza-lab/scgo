"""Point-group structural gate for nanoparticle/core modes."""

from __future__ import annotations

from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    allow_linear_supergroup,
    contains_required_point_group,
    enforce_exact_symmetry,
    point_group_applies,
    resolve_active_point_group,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.policy import SystemType
from scgo.system_types.structure_validation import StructureValidationPolicy


def apply_point_group_validation(
    atoms: Atoms,
    *,
    system_type: SystemType,
    n_slab: int = 0,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy | None = None,
    rewrite: bool = True,
) -> Atoms:
    """Analyze core symmetry, update tags, and enforce target PG when required.

    Exact gas: rewrite toward the target when ``rewrite`` is True; after energy
    is known (``rewrite=False``) never rewrite—raise if the subgroup rule fails.
    Surface/adsorbate: mark ``point_group_broken`` instead of raising.
    No target: ignore analysis failures so default searches are not blocked.
    """
    if not point_group_applies(system_type):
        return atoms

    flags = validation if validation is not None else StructureValidationPolicy()
    tol = float(flags.symmetry_tol)
    target = resolve_active_point_group(flags.target_point_group)
    n_core = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )

    from scgo.symmetry.analyze import analyze_cluster_symmetry

    try:
        sym = analyze_cluster_symmetry(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
    except SCGOValidationError:
        if target is None:
            return atoms
        raise

    if sym.n_core == 0:
        if target is None:
            return atoms
        exact = enforce_exact_symmetry(system_type)
        if exact:
            raise SCGOValidationError(
                f"Cannot enforce required point group {target!r} on an empty core."
            )
        apply_symmetry_tags(atoms, sym, target_point_group=target, broken=True)
        return atoms

    if target is None:
        apply_symmetry_tags(atoms, sym, target_point_group=None, broken=False)
        return atoms

    ok = contains_required_point_group(
        sym.point_group,
        target,
        detected_subgroups=sym.subgroups,
        use_known_higher_groups=allow_linear_supergroup(sym.n_core, target),
    )
    exact = enforce_exact_symmetry(system_type)

    if exact:
        if ok:
            apply_symmetry_tags(atoms, sym, target_point_group=target, broken=False)
            return atoms
        if not rewrite:
            raise SCGOValidationError(
                f"Cluster point group {sym.point_group!r} does not contain "
                f"required {target!r}."
            )
        from scgo.symmetry.representatives import symmetrize_cluster_core

        try:
            rewritten, _rms, sym2 = symmetrize_cluster_core(
                atoms,
                point_group=target,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
                rmsd_max=float(flags.symmetry_rmsd_max),
                target_point_group=target,
                update_tags=False,
            )
        except SCGOValidationError as exc:
            raise SCGOValidationError(
                f"Cluster point group {sym.point_group!r} does not contain "
                f"required {target!r}, and symmetrize failed: {exc}"
            ) from exc
        atoms.set_positions(rewritten.get_positions(), apply_constraint=False)
        apply_symmetry_tags(atoms, sym2, target_point_group=target, broken=False)
        return atoms

    apply_symmetry_tags(atoms, sym, target_point_group=target, broken=not ok)
    return atoms
