"""ASE constraints for adsorbates on a cluster."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

from scgo.cluster_adsorbate.helpers import resolve_adsorbate_slice_layout
from scgo.exceptions import SCGOValidationError
from scgo.utils.geometry_math import unwrap_connected_pbc
from scgo.utils.validation import extract_fixatoms_indices, normalize_atom_index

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


def _independent_distance_pairs_for_fragment(
    positions: np.ndarray,
    start_idx: int,
) -> list[tuple[int, int]]:
    """Select a shortest-first full-row-rank pairwise-distance basis for one fragment.

    Candidate pairs are sorted by ascending ``(d_ij, i, j)`` and orthogonalized
    greedily with Modified Gram-Schmidt on their distance-Jacobian rows so
    covalent bonds are always selected first while producing an exact-rank,
    non-redundant basis (e.g. rank 2 for linear CO2, 3 for H2O, 5 for planar
    H2CO, 6 for NH3, 9 for CH4, 12 for CH3OH). Collinear (``n >= 3``) bending
    and planar (``n >= 4``) out-of-plane modes have zero first-order
    pairwise-distance gradient, so the rank-reduced ``FixBondLengths`` basis
    preserves bond lengths and in-plane angles without SHAKE singularity.
    """
    frag_len = len(positions)
    if frag_len <= 1:
        return []
    if frag_len == 2:
        return [(start_idx, start_idx + 1)]

    cands: list[tuple[float, int, int]] = []
    for i in range(frag_len):
        for j in range(i + 1, frag_len):
            d_ij = float(np.linalg.norm(positions[i] - positions[j]))
            if np.isfinite(d_ij) and d_ij > 1e-12:
                cands.append((d_ij, i, j))
    if not cands:
        return []
    cands.sort()

    tol = 1e-8 * float(np.sqrt(2.0))
    max_rank = max(1, 3 * frag_len - 6)
    basis: list[np.ndarray] = []
    selected: list[tuple[int, int]] = []
    for d_ij, i, j in cands:
        vec = np.zeros(3 * frag_len, dtype=float)
        u_vec = (positions[i] - positions[j]) / d_ij
        vec[3 * i : 3 * i + 3] = u_vec
        vec[3 * j : 3 * j + 3] = -u_vec
        for _ in range(2):
            for q in basis:
                vec -= float(np.dot(q, vec)) * q
        norm = float(np.linalg.norm(vec))
        if norm > tol:
            basis.append(vec / norm)
            selected.append((start_idx + i, start_idx + j))
            if len(selected) >= max_rank:
                break
    return selected


def compute_adsorbate_internal_bond_pairs(
    atoms: Atoms,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
) -> list[tuple[int, int]]:
    """Return an independent intra-fragment distance basis for adsorbate atoms."""
    if adsorbate_definition is None:
        return []
    raw_fragment_lengths = adsorbate_definition.effective_fragment_lengths
    if not raw_fragment_lengths:
        return []
    ads_start, fragment_lengths = resolve_adsorbate_slice_layout(
        len(atoms),
        n_slab=n_slab,
        n_core=len(adsorbate_definition.core_symbols),
        raw_fragment_lengths=raw_fragment_lengths,
    )
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    bond_pairs: list[tuple[int, int]] = []
    cursor = ads_start
    for frag_len in fragment_lengths:
        frag_pos = unwrap_connected_pbc(
            positions[cursor : cursor + frag_len], cell, pbc
        )
        bond_pairs.extend(_independent_distance_pairs_for_fragment(frag_pos, cursor))
        cursor += frag_len
    return bond_pairs


def attach_adsorbate_internal_geometry_constraints(
    atoms: Atoms,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
) -> None:
    """Freeze an independent distance basis inside each adsorbate fragment.

    Preserves bond lengths and in-plane angles via rank-reduced
    ``FixBondLengths`` (collinear ``n >= 3`` bending and planar ``n >= 4``
    out-of-plane modes have zero first-order distance gradient) while allowing
    collective translation/rotation of each adsorbate fragment.
    """
    if (
        adsorbate_definition is None
        or not adsorbate_definition.effective_fragment_lengths
    ):
        return
    bond_pairs = compute_adsorbate_internal_bond_pairs(
        atoms, n_slab=n_slab, adsorbate_definition=adsorbate_definition
    )
    attach_fix_bond_lengths(atoms, bond_pairs)


def merge_fixatoms(
    atoms: Atoms,
    add_indices: Iterable[int] | None,
    *,
    replace_below: int | None = None,
) -> None:
    """Merge ``FixAtoms`` indices on ``atoms``, preserving non-``FixAtoms`` constraints.

    Normalizes negative ``FixAtoms`` indices via
    :func:`~scgo.utils.validation.extract_fixatoms_indices`. When
    ``replace_below`` is set, existing ``FixAtoms`` indices strictly below
    ``replace_below`` are dropped before unioning ``add_indices``.
    """
    existing = extract_fixatoms_indices(atoms)
    if replace_below is not None:
        cutoff = int(replace_below)
        existing = {idx for idx in existing if idx >= cutoff}
    n_atoms = len(atoms)
    added = {
        normalize_atom_index(int(idx), n_atoms, context="FixAtoms")
        for idx in (add_indices or ())
    }
    kept = [con for con in (atoms.constraints or []) if not isinstance(con, FixAtoms)]
    merged = sorted(existing | added)
    if merged:
        kept.insert(0, FixAtoms(indices=merged))
    atoms.set_constraint(kept)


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
    n_slab_i = int(n_slab)
    if n_slab_i < 0:
        raise SCGOValidationError(
            f"attach_core_fixatoms: n_slab must be >= 0, got {n_slab}"
        )
    end = n_slab_i + n_core_i
    if end > len(atoms):
        raise SCGOValidationError(
            f"attach_core_fixatoms: n_slab + n_core ({end}) exceeds len(atoms) ({len(atoms)})"
        )
    merge_fixatoms(atoms, range(n_slab_i, end))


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
    from scgo.surface.constraints import attach_slab_constraints_from_surface_config

    eff_n_slab = n_slab if surface_mode else 0
    if surface_mode and surface_config is None and eff_n_slab > 0:
        raise SCGOValidationError(
            "prepare_atoms_for_local_relax: surface_mode=True with n_slab > 0 "
            "requires surface_config so slab FixAtoms constraints are attached"
        )
    c = atoms.copy()
    if surface_mode and surface_config is not None:
        if n_slab < 0 or n_slab > len(surface_config.slab):
            raise SCGOValidationError(
                f"prepare_atoms_for_local_relax: n_slab={n_slab} must be in "
                f"[0, {len(surface_config.slab)}] for surface_config.slab"
            )
        if n_slab > 0:
            if n_slab == len(surface_config.slab):
                attach_slab_constraints_from_surface_config(c, surface_config)
            else:
                if n_slab > len(c):
                    raise SCGOValidationError(
                        f"prepare_atoms_for_local_relax: n_slab={n_slab} exceeds "
                        f"len(atoms)={len(c)}"
                    )
                merge_fixatoms(c, range(n_slab), replace_below=n_slab)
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
