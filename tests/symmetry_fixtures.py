"""Shared mono/bi/tri-metallic point-group cases for symmetry tests."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.initialization.initializers import compute_cell_side
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.assembly import build_symmetric_cluster
from scgo.symmetry.policy import contains_required_point_group
from scgo.utils.helpers import get_cluster_formula
from tests.helpers import write_minima_db

SYMMETRY_TEST_TOL = 1e-2

# Floors for Kabsch RMSD (Å) regression checks. Init floors apply only to cases
# with continuous AU freedom (see SYMMETRY_INIT_DIVERSITY_CASES); Oh Pt6 is an
# ideal scaffold and is intentionally excluded from init-diversity asserts.
SYMMETRY_INIT_MEAN_RMSD_MIN = 0.2
# Fraction of pairwise init distances that must clear the mean floor (one
# outlier must not hide a collapsed majority).
SYMMETRY_INIT_PAIR_FRACTION_MIN = 0.5
# AU mutation with move_strength=0.25: every accepted child must move at a
# geometry scale (free-axis steps use ≥50% of strength), not a 0.01 Å jitter.
# Planar 3-atom Cs triangles lose 3/6 in-plane DOFs to rigid alignment, so true
# Kabsch RMSD sits around ~0.08–0.15 Å.
SYMMETRY_MUTATION_PARENT_RMSD_MIN = 0.14
SYMMETRY_MUTATION_PARENT_RMSD_EACH_MIN = 0.075
SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN = 0.10
# Breathing is deterministic (first feasible scale); only parent distance matters.
SYMMETRY_BREATHING_PARENT_RMSD_MIN = 0.05
# Pairing: parents must be well separated so weight variation in [0.35, 0.65]
# yields distinct children (mean |Δw|≈0.1 → child↔child ≈ 0.1×sep).
SYMMETRY_PAIRING_PARENT_SEP_MIN = 1.5
SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN = 0.15
SYMMETRY_PAIRING_CHILD_PAIR_RMSD_MIN = 0.10
SYMMETRY_PAIRING_MIN_SUCCESS = 8  # of 10 trials
SYMMETRY_MUTATION_MIN_SUCCESS = 8  # of 12 trials
# Fragment exchange needs ≥2 AU representatives; floors match blend pairing.
SYMMETRY_FRAGMENT_EXCHANGE_MIN_SUCCESS = 8  # of 12 trials
SYMMETRY_FRAGMENT_MUTATION_MIN_SUCCESS = 8  # of 16 trials
SYMMETRY_FRAGMENT_MUTATION_PARENT_RMSD_MIN = 0.08
SYMMETRY_OPERATOR_DROP_MIN_SUCCESS = 12  # of 20 trials


@dataclass(frozen=True, slots=True)
class SymmetryClusterCase:
    """One (composition, target point group) case for init/mutation tests."""

    kind: str  # mono | bi | tri | molecular
    composition: tuple[str, ...]
    point_group: str
    label: str


SYMMETRY_CLUSTER_CASES: tuple[SymmetryClusterCase, ...] = (
    SymmetryClusterCase("molecular", ("O", "H", "H"), "C2v", "water_C2v"),
    SymmetryClusterCase("mono", ("Pt",) * 6, "Oh", "Pt6_Oh"),
    SymmetryClusterCase("mono", ("Pt",) * 4, "Td", "Pt4_Td"),
    SymmetryClusterCase("mono", ("Pt",) * 3, "D3h", "Pt3_D3h"),
    SymmetryClusterCase("mono", ("Pt",) * 19, "Oh", "Pt19_Oh"),
    SymmetryClusterCase("bi", ("Pt", "Au", "Au", "Au", "Au"), "Td", "PtAu4_Td"),
    SymmetryClusterCase("bi", ("Au", "Au", "Au", "Au", "Pt"), "Td", "Au4Pt_Td"),
    SymmetryClusterCase("bi", ("Pt", "Au", "Au"), "C2v", "PtAu2_C2v"),
    SymmetryClusterCase("bi", ("Au", "Ag", "Ag", "Au", "Ag", "Au"), "Cs", "Au3Ag3_Cs"),
    SymmetryClusterCase("tri", ("Cu", "Ag", "Au"), "Cs", "CuAgAu_Cs"),
    SymmetryClusterCase(
        "tri",
        ("Cu", "Cu", "Ag", "Ag", "Au", "Au"),
        "Cs",
        "Cu2Ag2Au2_Cs",
    ),
)

# ASE octahedron length=5 → 85 atoms (~100-atom class).
SYMMETRY_LARGE_CASES: tuple[SymmetryClusterCase, ...] = (
    SymmetryClusterCase("mono", ("Pt",) * 85, "Oh", "Pt85_Oh"),
)

# Multi-shell / alloy packing regressions (not folded into the small matrix:
# those cases already cover happy-path Wyckoff + scaffold).
SYMMETRY_PACKING_CASES: tuple[SymmetryClusterCase, ...] = (
    SymmetryClusterCase("mono", ("Pt",) * 17, "D6h", "Pt17_D6h"),
    SymmetryClusterCase("mono", ("Pt",) * 17, "C2v", "Pt17_C2v"),
    SymmetryClusterCase("mono", ("Pt",) * 17, "Td", "Pt17_Td"),
    SymmetryClusterCase("bi", ("Pt",) * 5 + ("Pd",) * 2, "C2v", "Pt5Pd2_C2v"),
    SymmetryClusterCase("bi", ("Pt",) * 5 + ("Pd",) * 2, "D3h", "Pt5Pd2_D3h"),
    SymmetryClusterCase("bi", ("Pt",) * 5 + ("Pd",) * 2, "S4", "Pt5Pd2_S4"),
    SymmetryClusterCase(
        "tri",
        ("Pt",) * 15 + ("Ni",) * 6 + ("Cu",) * 2,
        "D6h",
        "Pt15Ni6Cu2_D6h",
    ),
    SymmetryClusterCase(
        "tri",
        ("Pt",) * 15 + ("Ni",) * 6 + ("Cu",) * 2,
        "C3h",
        "Pt15Ni6Cu2_C3h",
    ),
    SymmetryClusterCase(
        "tri",
        ("Pt",) * 15 + ("Co",) * 6 + ("Fe",) * 2,
        "D6h",
        "Pt15Co6Fe2_D6h",
    ),
    SymmetryClusterCase(
        "tri",
        ("Pt",) * 15 + ("Co",) * 6 + ("Fe",) * 2,
        "D2d",
        "Pt15Co6Fe2_D2d",
    ),
)

# EMT-compatible exact-gas GA smoke (Co/Fe omitted: ASE EMT has no potential).
SYMMETRY_GA_SMOKE_CASES: tuple[SymmetryClusterCase, ...] = (
    SymmetryClusterCase("bi", ("Pt",) * 5 + ("Pd",) * 2, "C2v", "Pt5Pd2_C2v"),
    SymmetryClusterCase("mono", ("Pt",) * 17, "Td", "Pt17_Td"),
    SymmetryClusterCase(
        "tri",
        ("Pt",) * 15 + ("Ni",) * 6 + ("Cu",) * 2,
        "D6h",
        "Pt15Ni6Cu2_D6h",
    ),
)

# Breathing keeps high-order groups; rattle usually rejects Oh/Td after re-symmetrize.
SYMMETRY_MUTATION_GA_CASES: tuple[SymmetryClusterCase, ...] = tuple(
    case
    for case in SYMMETRY_CLUSTER_CASES
    if case.label in {"Pt6_Oh", "PtAu4_Td", "CuAgAu_Cs", "Au3Ag3_Cs"}
)

SYMMETRY_MUTATION_ALLOY_CASES: tuple[SymmetryClusterCase, ...] = tuple(
    case for case in SYMMETRY_MUTATION_GA_CASES if case.kind in {"bi", "tri"}
)

# Full-atom rattle re-symmetrizes reliably only for small low-order alloys.
SYMMETRY_RATTLE_SUCCESS_CASES: tuple[SymmetryClusterCase, ...] = tuple(
    case for case in SYMMETRY_MUTATION_GA_CASES if case.label == "CuAgAu_Cs"
)

# Seeds must explore distinct AU placements (not a single ideal scaffold).
# PtAu4 Td / Oh Pt6 are excluded: after NN rescale they are unique up to rotation.
SYMMETRY_INIT_DIVERSITY_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Au3Ag3_Cs"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "CuAgAu_Cs"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt5Pd2_C2v"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt17_Td"),
)

# Genetic operators must move coordinates while keeping the target PG.
SYMMETRY_OPERATOR_DIVERSITY_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu4_Td"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "CuAgAu_Cs"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt5Pd2_C2v"),
)

# Multi-orbit cases where AU blend (not a unary kick) must succeed.
SYMMETRY_PAIRING_BLEND_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu4_Td"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "CuAgAu_Cs"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt5Pd2_C2v"),
)

# Fragment exchange requires ≥2 representatives (mono-metal Oh/D3h have one).
SYMMETRY_FRAGMENT_EXCHANGE_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu2_C2v"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "CuAgAu_Cs"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt5Pd2_C2v"),
)

# Fragment mutation: free-axis edits work with one or more representatives.
SYMMETRY_FRAGMENT_MUTATION_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu2_C2v"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt3_D3h"),
)

# Operator-drop mutation needs a rich subgroup lattice.
SYMMETRY_OPERATOR_DROP_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt4_Td"),
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt3_D3h"),
)


def composition_list(case: SymmetryClusterCase) -> list[str]:
    return list(case.composition)


def kabsch_rmsd(positions_a: np.ndarray, positions_b: np.ndarray) -> float:
    """RMSD after optimal rigid alignment (centroids + rotation)."""
    a = np.asarray(positions_a, dtype=np.float64)
    b = np.asarray(positions_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError(
            f"position shapes must match and be non-empty, got {a.shape} vs {b.shape}"
        )
    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)
    corr = a0.T @ b0
    u, _s, vt = np.linalg.svd(corr)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    diff = a0 @ rot.T - b0
    return float(np.sqrt(float(np.sum(diff * diff)) / float(len(a))))


def pairwise_kabsch_rmsd(atoms_list: Sequence[Atoms]) -> list[float]:
    """All unique pairwise Kabsch RMSDs among ``atoms_list`` geometries."""
    vals: list[float] = []
    n = len(atoms_list)
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(
                kabsch_rmsd(
                    atoms_list[i].get_positions(), atoms_list[j].get_positions()
                )
            )
    return vals


def mean_pairwise_kabsch_rmsd(atoms_list: Sequence[Atoms]) -> float:
    vals = pairwise_kabsch_rmsd(atoms_list)
    if not vals:
        return 0.0
    return float(np.mean(vals))


def cell_side_for_composition(composition: Sequence[str]) -> float:
    """Cubic cell side from production ``compute_cell_side``."""
    return float(compute_cell_side(list(composition)))


def build_case_cluster(
    case: SymmetryClusterCase,
    rng: Generator,
    *,
    cell_side: float | None = None,
    tol: float = SYMMETRY_TEST_TOL,
    max_attempts: int = 60,
) -> Atoms:
    """Build a tagged symmetric cluster for ``case`` (Wyckoff, then scaffold)."""
    composition = composition_list(case)
    side = (
        float(cell_side)
        if cell_side is not None
        else cell_side_for_composition(composition)
    )
    return build_symmetric_cluster(
        composition,
        case.point_group,
        rng,
        cell_side=side,
        tol=tol,
        max_attempts=max_attempts,
    )


def case_ids(cases: Sequence[SymmetryClusterCase]) -> list[str]:
    return [c.label for c in cases]


def assert_has_point_group(
    atoms: Atoms,
    target_pg: str,
    *,
    tol: float = SYMMETRY_TEST_TOL,
    use_known_higher_groups: bool = True,
) -> None:
    """Assert ``atoms`` satisfies ``target_pg`` (or a supergroup) at ``tol``."""
    sym = analyze_cluster_symmetry(atoms, tol=tol)
    assert contains_required_point_group(
        sym.point_group,
        target_pg,
        detected_subgroups=sym.subgroups,
        use_known_higher_groups=use_known_higher_groups,
    ), (
        f"Expected PG >= {target_pg!r}, got {sym.point_group!r} "
        f"(subgroups={sym.subgroups})"
    )


def write_seed_db(
    db_path: Path,
    entries: Sequence[tuple[float, Atoms]],
    *,
    cell_side: float | None = 20.0,
) -> Path:
    """Write ``(energy, atoms)`` entries as final minima with ``gaid`` tags."""
    rows: list[tuple[Atoms, float, dict[str, int]]] = []
    for idx, (energy, atoms) in enumerate(entries):
        cp = atoms.copy()
        if cell_side is not None:
            cp.set_cell([cell_side, cell_side, cell_side])
            cp.center()
        rows.append((cp, float(energy), {"gaid": idx + 1}))
    return write_minima_db(db_path, rows)


def write_formula_seed_dbs(tmp_path: Path, clusters: Sequence[Atoms]) -> str:
    """Write clusters under ``{Formula}_searches/run_000/{Formula}.db``; return glob."""
    by_formula: dict[str, list[Atoms]] = defaultdict(list)
    for atoms in clusters:
        by_formula[get_cluster_formula(list(atoms.get_chemical_symbols()))].append(
            atoms
        )
    for formula, group in by_formula.items():
        write_minima_db(
            tmp_path / f"{formula}_searches" / "run_000" / f"{formula}.db",
            [(a, float(i + 1), {"confid": i + 1}) for i, a in enumerate(group)],
        )
    return str(tmp_path / "**" / "*.db")
