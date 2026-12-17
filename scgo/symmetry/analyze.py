"""Point-group analysis of the nanoparticle/core slice."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import molsymm
import numpy as np
from ase import Atoms

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.policy import _INFINITE_POINT_GROUPS, normalize_point_group
from scgo.system_types.composition import AdsorbateDefinition


@dataclass(frozen=True)
class ClusterSymmetry:
    """In-memory point-group summary for a cluster core."""

    point_group: str
    order: int
    symmetry_number: int
    subgroups: list[str] = field(default_factory=list)
    representative_indices: list[int] = field(default_factory=list)
    tol: float = DEFAULT_SYMMETRY_TOL
    n_core: int = 0
    core_start: int = 0
    atomic_numbers: list[int] = field(default_factory=list)


def resolve_core_bounds(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> tuple[int, int]:
    """Return ``(core_start, core_end)`` index bounds for the nanoparticle core.

    Layout is ``[slab][core][adsorbate...]``. When ``n_core`` / adsorbate
    definition are omitted, the entire mobile region after the slab is the core.
    """
    n = len(atoms)
    n_slab_i = max(0, int(n_slab))
    if n_slab_i > n:
        raise SCGOValidationError(f"n_slab={n_slab_i} exceeds structure length {n}.")
    if n_core is not None:
        n_core_i = int(n_core)
    elif adsorbate_definition is not None:
        n_core_i = int(adsorbate_definition.n_core)
    else:
        n_core_i = n - n_slab_i
    if n_core_i < 0:
        raise SCGOValidationError(f"n_core must be >= 0, got {n_core_i}.")
    core_end = n_slab_i + n_core_i
    if core_end > n:
        raise SCGOValidationError(
            f"Core slice [{n_slab_i}:{core_end}] exceeds structure length {n}."
        )
    return n_slab_i, core_end


def extract_cluster_core(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> Atoms:
    """Return a copy of the cluster-core atoms only."""
    start, end = resolve_core_bounds(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    return atoms[start:end].copy()


def _atomic_numbers_from_atoms(core: Atoms) -> list[int]:
    zs: list[int] = []
    for raw in core.get_atomic_numbers():
        z = int(raw)
        if z <= 0:
            raise SCGOValidationError(
                f"Invalid atomic number for symmetry analysis: {z}."
            )
        zs.append(z)
    return zs


def _validate_tol(tol: float) -> float:
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise SCGOValidationError(
            f"Symmetry tolerance must be finite and > 0; got {tol!r}."
        )
    return tol_f


def _prepare_molsymm_positions(positions: np.ndarray, expected_len: int) -> np.ndarray:
    """Validate finite ``(n, 3)`` coordinates and convert to Fortran float64."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise SCGOValidationError(f"positions must have shape (n, 3); got {pos.shape}.")
    if pos.shape[0] != expected_len:
        raise SCGOValidationError(
            "atomic_numbers and positions length mismatch for symmetry analysis."
        )
    if not np.all(np.isfinite(pos)):
        raise SCGOValidationError(
            "positions contain non-finite values (NaN or Inf) for symmetry analysis."
        )
    return np.asfortranarray(pos, dtype=np.float64)


def analyze_positions(
    atomic_numbers: list[int],
    positions: np.ndarray,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> ClusterSymmetry:
    """Analyze a bare Cartesian geometry (no slab/adsorbate context)."""
    tol_f = _validate_tol(tol)
    if len(atomic_numbers) == 0:
        return ClusterSymmetry(
            point_group="Kh",
            order=0,
            symmetry_number=1,
            subgroups=["C1", "Kh"],
            representative_indices=[],
            tol=tol_f,
            n_core=0,
            core_start=0,
            atomic_numbers=[],
        )
    pos = _prepare_molsymm_positions(positions, len(atomic_numbers))
    try:
        analysis = molsymm.analyze(atomic_numbers, pos, primary=tol_f)
    except RuntimeError as exc:
        raise SCGOValidationError(f"Point-group analysis failed: {exc}") from exc

    raw_pg = str(analysis.point_group).strip()
    if not raw_pg:
        raise SCGOValidationError(
            "molsymm returned an empty point-group label for the structure."
        )
    pg = normalize_point_group(raw_pg) or "C1"
    subgroups = [normalize_point_group(s) or s for s in list(analysis.subgroups)]
    reps: list[int] = []
    if int(analysis.order) > 0 and pg not in _INFINITE_POINT_GROUPS:
        try:
            frag = analysis.fragmentation()
            reps = [int(i) for i in frag.representatives]
        except RuntimeError as exc:
            raise SCGOValidationError(
                f"Point-group fragmentation failed for {pg!r}: {exc}"
            ) from exc

    return ClusterSymmetry(
        point_group=pg,
        order=int(analysis.order),
        symmetry_number=int(analysis.symmetry_number),
        subgroups=subgroups,
        representative_indices=reps,
        tol=tol_f,
        n_core=len(atomic_numbers),
        core_start=0,
        atomic_numbers=list(atomic_numbers),
    )


def analyze_cluster_symmetry(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> ClusterSymmetry:
    """Run molsymm on the nanoparticle/core slice of ``atoms``."""
    start, end = resolve_core_bounds(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    core = atoms[start:end]
    zs = _atomic_numbers_from_atoms(core)
    return replace(
        analyze_positions(zs, core.get_positions(), tol=tol),
        core_start=start,
    )


def molsymm_analysis_for_core(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> tuple[Any, int, int]:
    """Return ``(molsymm.Analysis, core_start, core_end)`` for core fragmentation paths."""
    start, end = resolve_core_bounds(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    core = atoms[start:end]
    zs = _atomic_numbers_from_atoms(core)
    if not zs:
        raise SCGOValidationError("Cannot build molsymm Analysis for empty core.")
    tol_f = _validate_tol(tol)
    pos = _prepare_molsymm_positions(core.get_positions(), len(zs))
    try:
        analysis = molsymm.analyze(zs, pos, primary=tol_f)
    except RuntimeError as exc:
        raise SCGOValidationError(f"Point-group analysis failed: {exc}") from exc
    return analysis, start, end
