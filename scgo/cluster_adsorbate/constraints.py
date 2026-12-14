"""ASE constraints for adsorbates on a cluster."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
from scgo.exceptions import SCGOValidationError

if TYPE_CHECKING:
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.system_types import AdsorbateDefinition, AdsorbateFragmentInput


def attach_fix_bond_lengths(
    atoms: Atoms,
    bond_pairs: Sequence[tuple[int, int]],
) -> None:
    """Append one :class:`~ase.constraints.FixBondLengths` for all pairs (global indices).

    A single multi-pair constraint is used (instead of one
    :class:`~ase.constraints.FixBondLength` per pair) because the per-pair
    constraints are applied sequentially and each one undoes the previous
    correction, so a rigid multi-atom fragment is not actually held rigid.

    Raises:
        SCGOValidationError: If a pair is out of range, self-paired, or duplicated.
    """
    n = len(atoms)
    seen: set[tuple[int, int]] = set()
    # Replace any prior FixBondLengths; keep FixAtoms and other constraint types.
    new_constraints: list = [
        c for c in (atoms.constraints or []) if not isinstance(c, FixBondLengths)
    ]
    pairs: list[tuple[int, int]] = []
    for a, b in bond_pairs:
        if not (0 <= a < n and 0 <= b < n):
            raise SCGOValidationError(
                f"Invalid bond pair ({a}, {b}) for structure with {n} atoms"
            )
        if a == b:
            raise SCGOValidationError(
                f"bond pair ({a}, {b}) must be two distinct atoms"
            )
        key = (min(a, b), max(a, b))
        if key in seen:
            raise SCGOValidationError(f"duplicate bond pair {key}")
        seen.add(key)
        pairs.append((int(a), int(b)))
    if pairs:
        new_constraints.append(FixBondLengths(pairs))
    atoms.set_constraint(new_constraints)


def attach_adsorbate_internal_geometry_constraints(
    atoms: Atoms,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
) -> None:
    """Freeze pairwise distances inside each adsorbate fragment.

    This enforces rigid internal geometry for adsorbates while still allowing
    collective translation/rotation of each adsorbate fragment.
    """
    if adsorbate_definition is None:
        return
    n_slab_int = int(n_slab)
    if n_slab_int < 0:
        raise SCGOValidationError(f"n_slab must be non-negative, got {n_slab_int}")
    core_symbols = adsorbate_definition.core_symbols
    fragment_lengths = parse_positive_fragment_lengths(
        adsorbate_definition.effective_fragment_lengths
    )

    ads_start = n_slab_int + len(core_symbols)
    expected_atoms = ads_start + sum(fragment_lengths)
    if expected_atoms != len(atoms):
        raise SCGOValidationError(
            f"Expected {expected_atoms} atoms "
            f"(n_slab={n_slab_int}, n_core={len(core_symbols)}, "
            f"fragments={fragment_lengths}), got {len(atoms)}"
        )

    bond_pairs: list[tuple[int, int]] = []
    cursor = ads_start
    for frag_len in fragment_lengths:
        for i in range(cursor, cursor + frag_len):
            for j in range(i + 1, cursor + frag_len):
                bond_pairs.append((i, j))
        cursor += frag_len

    attach_fix_bond_lengths(atoms, bond_pairs)


def attach_core_fixatoms(
    atoms: Atoms,
    *,
    n_slab: int,
    n_core: int,
) -> None:
    """Union nanoparticle core indices ``[n_slab, n_slab + n_core)`` into ``FixAtoms``."""
    n_core_i = int(n_core)
    if n_core_i <= 0:
        return
    n_slab_i = max(0, int(n_slab))
    end = n_slab_i + n_core_i
    if end > len(atoms):
        raise SCGOValidationError(
            f"attach_core_fixatoms: n_slab + n_core ({end}) exceeds len(atoms) ({len(atoms)})"
        )
    existing_fixed: set[int] = set()
    kept: list = []
    for con in atoms.constraints or []:
        if isinstance(con, FixAtoms):
            existing_fixed.update(int(i) for i in con.get_indices())
        else:
            kept.append(con)
    merged = sorted(existing_fixed | set(range(n_slab_i, end)))
    if merged:
        kept.insert(0, FixAtoms(indices=merged))
    atoms.set_constraint(kept)


def resolve_reference_core_atoms(
    reference_core: Atoms,
    *,
    core_symbols: Sequence[str],
    slab_ref: Atoms | None = None,
) -> Atoms:
    """Validate ``reference_core`` (``n_core`` or ``n_slab + n_core``) and return the ``n_core`` slice."""
    core_list = [str(s) for s in core_symbols]
    n_core = len(core_list)
    ref = reference_core.copy()
    if slab_ref is not None:
        n_slab = len(slab_ref)
        if len(ref) == n_slab + n_core:
            if (
                list(ref.get_chemical_symbols()[:n_slab])
                != list(slab_ref.get_chemical_symbols())
                or list(ref.get_chemical_symbols()[n_slab:]) != core_list
            ):
                raise SCGOValidationError(
                    "reference_core (slab + core) symbols do not match "
                    "surface_config.slab + core_symbols."
                )
            core_out = ref[n_slab:].copy()
        elif len(ref) == n_core and list(ref.get_chemical_symbols()) == core_list:
            core_out = ref
        else:
            raise SCGOValidationError(
                f"reference_core must have {n_core} atoms matching {core_list} "
                f"(or {n_slab + n_core} slab+core atoms), got {ref.get_chemical_symbols()}."
            )
        core_out.set_cell(slab_ref.get_cell())
        core_out.set_pbc(slab_ref.get_pbc())
        return core_out
    if len(ref) != n_core or list(ref.get_chemical_symbols()) != core_list:
        raise SCGOValidationError(
            f"reference_core must have {n_core} atoms matching {core_list}, "
            f"got {ref.get_chemical_symbols()}."
        )
    return ref


def prepare_atoms_for_local_relax(
    atoms: Atoms,
    *,
    surface_mode: bool,
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    freeze_adsorbate_internal_geometry: bool,
    adsorbate_definition: AdsorbateDefinition | None,
    adsorbate_fragment_templates: AdsorbateFragmentInput | None,
    freeze_core_geometry: bool = False,
) -> Atoms:
    """Copy ``atoms`` and attach slab, core, and adsorbate constraints for relaxation.

    Mirrors the freeze/constrain sequence used by both basin hopping and the
    genetic algorithm: optional slab ``FixAtoms``, optional rigid nanoparticle
    core ``FixAtoms``, plus optional rigid adsorbate-internal-geometry
    constraints. Returns the copied, constrained structure (input unmodified).
    """
    from scgo.cluster_adsorbate.rigid import enforce_frozen_adsorbate_geometry
    from scgo.surface.constraints import attach_slab_constraints

    eff_n_slab = n_slab if surface_mode else 0
    c = atoms.copy()
    if surface_mode and surface_config is not None and n_slab > 0:
        attach_slab_constraints(
            c,
            n_slab,
            fix_all_slab_atoms=surface_config.fix_all_slab_atoms,
            n_fix_bottom_slab_layers=surface_config.n_fix_bottom_slab_layers,
            n_relax_top_slab_layers=surface_config.n_relax_top_slab_layers,
            surface_normal_axis=surface_config.surface_normal_axis,
            reference_slab_positions=(
                surface_config.slab.get_positions()
                if len(surface_config.slab) == n_slab
                else None
            ),
        )
    if freeze_core_geometry and adsorbate_definition is not None:
        attach_core_fixatoms(
            c,
            n_slab=eff_n_slab,
            n_core=len(adsorbate_definition.core_symbols),
        )
    if freeze_adsorbate_internal_geometry:
        enforce_frozen_adsorbate_geometry(
            c,
            n_slab=eff_n_slab,
            adsorbate_definition=adsorbate_definition,
            fragment_templates=adsorbate_fragment_templates,
        )
        attach_adsorbate_internal_geometry_constraints(
            c,
            n_slab=eff_n_slab,
            adsorbate_definition=adsorbate_definition,
        )
    return c
