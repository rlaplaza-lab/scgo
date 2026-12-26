"""Reusable slab and surface presets for runners and benchmarks.

Note on the adsorption-height window: presets leave ``adsorption_height_min``
and ``adsorption_height_max`` as ``None`` so deposition derives the full
covalent window from the steric floor (``0.7 * (r_i + r_j)``) to the bond
cutoff (``connectivity_factor * (r_i + r_j)``). Accepted placements are also
gated by ``atoms_too_close_two_sets`` at the same 0.7 floor (Pt–C stays at
least 1.48 Å).
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import graphene
from ase.geometry import find_mic

from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.surface.config import SurfaceSystemConfig, normalize_slab_pbc
from scgo.surface.layers import top_slab_layer_indices
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.geometry_math import in_plane_mic_distance_sq
from scgo.utils.validation import validate_int_bounds, validate_positive

# Graphene in-plane lattice constant and graphite AB interlayer spacing (Å)
GRAPHENE_LATTICE_A = 2.46
GRAPHITE_INTERLAYER_DISTANCE = 3.35
DEFAULT_DEFECT_BIAS_PROBABILITY = 0.5
_GRAPHITE_PRESET_MAX_PLACEMENT_ATTEMPTS = 1000

# HOPG 5×5 × 3-layer slab (150 C atoms; in-plane footprint matches HOPG_5-5_3-layers).
HOPG_5X5_LAYERS = 3
HOPG_5X5_REPEAT_XY = 5
# Total vacuum padding along the surface normal (split equally above/below the
# slab stack). 30 Å gives ~15 Å clearance per side so Pt12-scale clusters with
# adsorbates do not approach the bottom slab layer through the finite cell.
HOPG_5X5_VACUUM = 30.0
HOPG_5X5_CELL_HEIGHT_ANGSTROM = (
    HOPG_5X5_LAYERS - 1
) * GRAPHITE_INTERLAYER_DISTANCE + HOPG_5X5_VACUUM

# Shared defaults for all graphite / graphene surface presets (same supercell).
DEFAULT_GRAPHITE_SLAB_LAYERS = HOPG_5X5_LAYERS
DEFAULT_GRAPHITE_SLAB_REPEAT_XY = HOPG_5X5_REPEAT_XY
DEFAULT_GRAPHITE_SLAB_VACUUM = HOPG_5X5_VACUUM
DEFAULT_GRAPHENE_NX = HOPG_5X5_REPEAT_XY
DEFAULT_GRAPHENE_NY = HOPG_5X5_REPEAT_XY
DEFAULT_GRAPHENE_CELL_HEIGHT = HOPG_5X5_CELL_HEIGHT_ANGSTROM


def build_graphite_slab(
    *,
    layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
) -> Atoms:
    """Build a graphite slab with periodic in-plane boundary conditions.

    Creates a multi-layer graphite slab with correct interlayer spacing
    (~3.35 Angstroms). Each layer is a graphene sheet, and layers are stacked
    with the graphite interlayer distance.

    ``vacuum`` is total extra padding along the surface normal (not per-side):
    ``cell_z = (layers - 1) * 3.35 + vacuum``, with the stack centered.
    """
    validate_int_bounds("layers", layers, min_val=1)
    validate_int_bounds("repeat_xy", repeat_xy, min_val=1)
    validate_positive("vacuum", vacuum, strict=True)

    prim = graphene(formula="C2", a=GRAPHENE_LATTICE_A, vacuum=0.0)
    prim_positions = prim.get_positions()
    prim_positions[:, 2] = 0.0
    prim.set_positions(prim_positions)
    prim_cell = np.asarray(prim.get_cell(), dtype=float)
    # Bernal AB: shift odd layers by (2*a1 + a2) / 3 on the primitive cell
    # (one C-C bond vector, so half of layer 1 sits atop layer 0 and half sits
    # over hexagon centers).
    ab_shift = (2.0 * prim_cell[0] + prim_cell[1]) / 3.0

    single_layer = prim.repeat((repeat_xy, repeat_xy, 1))
    base_positions = single_layer.get_positions()
    base_symbols = single_layer.get_chemical_symbols()

    layer_blocks = [base_positions.copy()]
    for layer_idx in range(1, layers):
        layer_positions = base_positions.copy()
        layer_positions[:, 2] += layer_idx * GRAPHITE_INTERLAYER_DISTANCE
        if layer_idx % 2 == 1:
            layer_positions[:, :2] += ab_shift[:2]
        layer_blocks.append(layer_positions)
    all_positions = np.vstack(layer_blocks)
    all_symbols = list(base_symbols) * layers

    cell = single_layer.get_cell().copy()
    cell[2, 2] = (layers - 1) * GRAPHITE_INTERLAYER_DISTANCE + vacuum
    all_positions[:, 2] += vacuum / 2.0

    slab = Atoms(
        symbols=all_symbols,
        positions=all_positions,
        cell=cell,
        pbc=(True, True, False),
    )
    normalize_slab_pbc(slab)
    slab.wrap()
    return slab


def _default_surface_system_config(
    slab: Atoms,
    name: str,
    *,
    adsorption_height_min: float | None = None,
    adsorption_height_max: float | None = None,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor,
    defect_bias_probability: float = 0.0,
    n_relax_top_slab_layers: int | None = 1,
) -> SurfaceSystemConfig:
    """Shared ``SurfaceSystemConfig`` defaults for graphite/graphene presets."""
    return SurfaceSystemConfig(
        slab=slab,
        name=name,
        adsorption_height_min=adsorption_height_min,
        adsorption_height_max=adsorption_height_max,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=n_relax_top_slab_layers,
        comparator_use_mic=True,
        max_placement_attempts=_GRAPHITE_PRESET_MAX_PLACEMENT_ATTEMPTS,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=defect_bias_probability,
    )


def _central_atom_index(atoms: Atoms, *, surface_normal_axis: int = 2) -> int:
    """Index of the atom closest to the in-plane cell center in Cartesian distance."""
    scaled = atoms.get_scaled_positions(wrap=True)
    in_plane = [i for i in range(3) if i != surface_normal_axis]
    pts = scaled[:, in_plane]
    cart_deltas = (pts - 0.5) @ np.asarray(atoms.cell, dtype=float)[in_plane]
    dist2 = np.sum(cart_deltas**2, axis=1)
    return int(np.argmin(dist2))


def build_graphene_slab(
    *,
    nx: int = DEFAULT_GRAPHENE_NX,
    ny: int = DEFAULT_GRAPHENE_NY,
    a: float = GRAPHENE_LATTICE_A,
    cell_height: float = DEFAULT_GRAPHENE_CELL_HEIGHT,
) -> Atoms:
    """Build a single-layer (monolayer) graphene slab.

    The graphene sheet lies in the ``x-y`` plane and is centered along ``z``.
    The cell length along the surface normal (``z``) is set explicitly to
    ``cell_height`` (matching the Chepkasov "cell height normal to graphene"
    semantics). The slab uses slab-style PBC — periodic in-plane and open along
    the vacuum axis — consistent with :func:`~scgo.surface.presets.build_graphite_slab` and the rest
    of the surface pipeline (deposition, constraints, comparators).
    """
    validate_int_bounds("nx", nx, min_val=1)
    validate_int_bounds("ny", ny, min_val=1)
    validate_positive("cell_height", cell_height, strict=True)

    slab = graphene(a=a, size=(nx, ny, 1), vacuum=0.0)

    cell = slab.get_cell()
    cell[2, 2] = cell_height
    slab.set_cell(cell, scale_atoms=False)

    positions = slab.get_positions()
    positions[:, 2] = cell_height / 2.0
    slab.set_positions(positions)
    normalize_slab_pbc(slab)
    slab.wrap()
    return slab


def build_monovacancy_graphene_slab(
    *,
    nx: int = DEFAULT_GRAPHENE_NX,
    ny: int = DEFAULT_GRAPHENE_NY,
    a: float = GRAPHENE_LATTICE_A,
    cell_height: float = DEFAULT_GRAPHENE_CELL_HEIGHT,
    reconstruct: bool = False,
    reconstruction_shift: float = 0.10,
) -> Atoms:
    """Build a monolayer graphene slab with a single carbon monovacancy.

    The central atom (closest to the in-plane cell center) is removed. The
    removed atom's Cartesian position and original index are recorded on the
    returned ``Atoms.info`` so the deposition pipeline can bias cluster placement
    onto the vacancy. When ``reconstruct`` is True, the two nearest vacancy
    neighbors are displaced along their bond axes (Jahn-Teller seed).
    """
    pristine = build_graphene_slab(nx=nx, ny=ny, a=a, cell_height=cell_height)
    removed = _central_atom_index(pristine)
    vacancy_position = pristine.get_positions()[removed].copy()

    defective = pristine.copy()
    del defective[removed]

    if reconstruct:
        pos = defective.get_positions()
        deltas, dists = find_mic(pos - vacancy_position, defective.cell, defective.pbc)
        neighbors = np.argsort(dists)[:3]
        for k, idx in enumerate(neighbors[:2]):
            direction = deltas[idx]
            norm = float(dists[idx])
            if norm > 1e-12:
                direction = direction / norm
                sign = 1.0 if k % 2 == 0 else -1.0
                pos[idx] += sign * reconstruction_shift * direction
        defective.set_positions(pos)
        defective.wrap()

    defective.info["vacancy_removed_original_index_zero_based"] = int(removed)
    defective.info["vacancy_cartesian_angstrom"] = vacancy_position.tolist()
    return defective


def make_graphene_surface_config(
    *,
    nx: int = DEFAULT_GRAPHENE_NX,
    ny: int = DEFAULT_GRAPHENE_NY,
    a: float = GRAPHENE_LATTICE_A,
    cell_height: float = DEFAULT_GRAPHENE_CELL_HEIGHT,
    monovacancy: bool = False,
    reconstruct: bool = False,
    reconstruction_shift: float = 0.10,
    name: str = "graphene",
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    defect_bias_probability: float | None = None,
) -> SurfaceSystemConfig:
    """Single-layer graphene (or monovacancy) preset for ``surface_cluster`` search."""
    if defect_bias_probability is None:
        defect_bias_probability = (
            DEFAULT_DEFECT_BIAS_PROBABILITY if monovacancy else 0.0
        )

    if monovacancy:
        slab = build_monovacancy_graphene_slab(
            nx=nx,
            ny=ny,
            a=a,
            cell_height=cell_height,
            reconstruct=reconstruct,
            reconstruction_shift=reconstruction_shift,
        )
        if name == "graphene":
            name = "graphene_monovacancy"
    else:
        slab = build_graphene_slab(nx=nx, ny=ny, a=a, cell_height=cell_height)

    return _default_surface_system_config(
        slab,
        name,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=defect_bias_probability,
        n_relax_top_slab_layers=None,
    )


def _classify_graphite_top_sublattice(
    slab: Atoms,
    top_atom_indices: list[int],
    *,
    layers: int,
    surface_normal_axis: int = 2,
) -> list[str]:
    """Classify top-layer sites as Bernal ``'alpha'`` (atop) or ``'beta'`` (hollow)."""
    n_per_layer = len(slab) // layers
    pos = slab.get_positions()
    lower = pos[(layers - 2) * n_per_layer : (layers - 1) * n_per_layer]
    d_xy_sq = in_plane_mic_distance_sq(
        pos[top_atom_indices],
        lower,
        cell=slab.cell.array,
        pbc=slab.get_pbc(),
        surface_normal_axis=surface_normal_axis,
    )
    return ["alpha" if d_sq < 0.01 else "beta" for d_sq in np.min(d_xy_sq, axis=1)]


def _sample_graphite_top_sites(
    *,
    layers: int,
    vacuum: float,
    repeat_xy: int,
    count: int,
    count_name: str,
    seed: int,
    strict_less: bool,
) -> tuple[Atoms, list[int]]:
    validate_int_bounds(count_name, count, min_val=1)
    slab = build_graphite_slab(layers=layers, vacuum=vacuum, repeat_xy=repeat_xy)
    top_idx = top_slab_layer_indices(np.asarray(slab.get_positions()), 2)
    if (count >= len(top_idx)) if strict_less else (count > len(top_idx)):
        op = "must be <" if strict_less else "exceeds"
        raise SCGOValidationError(
            f"{count_name}={count} {op} top-layer atom count {len(top_idx)}"
        )
    chosen = sorted(
        np.random.default_rng(seed).choice(top_idx, size=count, replace=False).tolist()
    )
    return slab, [int(i) for i in chosen]


def build_defected_graphite_slab(
    *,
    layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    n_vacancies: int = 1,
    seed: int = 0,
) -> Atoms:
    """Build graphite with ``n_vacancies`` removed from the top layer."""
    slab, remove = _sample_graphite_top_sites(
        layers=layers,
        vacuum=vacuum,
        repeat_xy=repeat_xy,
        count=n_vacancies,
        count_name="n_vacancies",
        seed=seed,
        strict_less=True,
    )
    remove_set = set(remove)
    positions = slab.get_positions()
    vacancy_positions = [positions[i].tolist() for i in remove]
    out = slab[[i for i in range(len(slab)) if i not in remove_set]]
    out.info["vacancy_removed_original_index_zero_based"] = remove[0]
    out.info["vacancies_removed_original_indices_zero_based"] = remove
    out.info["vacancy_cartesian_angstrom"] = vacancy_positions[0]
    out.info["vacancies_cartesian_angstrom"] = vacancy_positions
    if layers >= 2:
        out.info["vacancies_sublattice"] = _classify_graphite_top_sublattice(
            slab, remove, layers=layers, surface_normal_axis=2
        )
    return out


def build_n_doped_graphite_slab(
    *,
    layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    n_dopants: int = 1,
    seed: int = 0,
) -> Atoms:
    """Build graphite with ``n_dopants`` top-layer C atoms substituted by N."""
    slab, doped = _sample_graphite_top_sites(
        layers=layers,
        vacuum=vacuum,
        repeat_xy=repeat_xy,
        count=n_dopants,
        count_name="n_dopants",
        seed=seed,
        strict_less=False,
    )
    symbols = slab.get_chemical_symbols()
    for i in doped:
        symbols[i] = "N"
    out = slab.copy()
    out.set_chemical_symbols(symbols)
    return out


def _graphite_surface_config(
    slab: Atoms,
    name: str,
    *,
    slab_layers: int,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor,
    defect_bias_probability: float = 0.0,
) -> SurfaceSystemConfig:
    return _default_surface_system_config(
        slab,
        name,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=defect_bias_probability,
        n_relax_top_slab_layers=None if slab_layers == 1 else 1,
    )


def make_graphite_surface_config(
    *,
    slab_layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    slab_repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> SurfaceSystemConfig:
    """Graphite slab preset (top layer relaxes with adsorbate during GO/NEB)."""
    slab = build_graphite_slab(
        layers=slab_layers, vacuum=vacuum, repeat_xy=slab_repeat_xy
    )
    return _graphite_surface_config(
        slab,
        "graphite",
        slab_layers=slab_layers,
        structure_connectivity_factor=structure_connectivity_factor,
    )


def make_defected_graphite_surface_config(
    *,
    slab_layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    slab_repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    n_vacancies: int = 1,
    seed: int = 0,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    defect_bias_probability: float | None = None,
) -> SurfaceSystemConfig:
    """Defected graphite preset; default ``defect_bias_probability=0.5``."""
    slab = build_defected_graphite_slab(
        layers=slab_layers,
        vacuum=vacuum,
        repeat_xy=slab_repeat_xy,
        n_vacancies=n_vacancies,
        seed=seed,
    )
    return _graphite_surface_config(
        slab,
        "defected_graphite",
        slab_layers=slab_layers,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=(
            DEFAULT_DEFECT_BIAS_PROBABILITY
            if defect_bias_probability is None
            else defect_bias_probability
        ),
    )


def build_hopg_5x5_graphite_slab(*, vacuum: float = HOPG_5X5_VACUUM) -> Atoms:
    """Build a 5×5 HOPG slab with three Bernal layers (150 C atoms)."""
    return build_graphite_slab(vacuum=vacuum)


def build_hopg_5x5_defected_graphite_slab(
    *, n_vacancies: int = 1, seed: int = 0, vacuum: float = HOPG_5X5_VACUUM
) -> Atoms:
    """HOPG 5×5 graphite with top-layer vacancies removed."""
    return build_defected_graphite_slab(
        vacuum=vacuum, n_vacancies=n_vacancies, seed=seed
    )


def make_hopg_5x5_graphite_surface_config(
    *,
    vacuum: float = HOPG_5X5_VACUUM,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> SurfaceSystemConfig:
    """Graphite preset using the HOPG 5×5 × 3-layer benchmark slab."""
    return make_graphite_surface_config(
        vacuum=vacuum,
        structure_connectivity_factor=structure_connectivity_factor,
    )


def make_hopg_5x5_defected_graphite_surface_config(
    *,
    n_vacancies: int = 1,
    seed: int = 0,
    vacuum: float = HOPG_5X5_VACUUM,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    defect_bias_probability: float | None = None,
) -> SurfaceSystemConfig:
    """Defected-graphite preset on the HOPG 5×5 × 3-layer benchmark slab."""
    return make_defected_graphite_surface_config(
        vacuum=vacuum,
        n_vacancies=n_vacancies,
        seed=seed,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=defect_bias_probability,
    )


def make_n_doped_graphite_surface_config(
    *,
    slab_layers: int = DEFAULT_GRAPHITE_SLAB_LAYERS,
    slab_repeat_xy: int = DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    vacuum: float = DEFAULT_GRAPHITE_SLAB_VACUUM,
    n_dopants: int = 1,
    seed: int = 0,
    structure_connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    defect_bias_probability: float | None = None,
) -> SurfaceSystemConfig:
    """N-doped graphite preset; default ``defect_bias_probability=0.5``."""
    slab = build_n_doped_graphite_slab(
        layers=slab_layers,
        vacuum=vacuum,
        repeat_xy=slab_repeat_xy,
        n_dopants=n_dopants,
        seed=seed,
    )
    return _graphite_surface_config(
        slab,
        "n_doped_graphite",
        slab_layers=slab_layers,
        structure_connectivity_factor=structure_connectivity_factor,
        defect_bias_probability=(
            DEFAULT_DEFECT_BIAS_PROBABILITY
            if defect_bias_probability is None
            else defect_bias_probability
        ),
    )


__all__ = [
    "DEFAULT_DEFECT_BIAS_PROBABILITY",
    "DEFAULT_GRAPHITE_SLAB_LAYERS",
    "DEFAULT_GRAPHITE_SLAB_REPEAT_XY",
    "DEFAULT_GRAPHITE_SLAB_VACUUM",
    "DEFAULT_GRAPHENE_NX",
    "DEFAULT_GRAPHENE_NY",
    "DEFAULT_GRAPHENE_CELL_HEIGHT",
    "GRAPHENE_LATTICE_A",
    "GRAPHITE_INTERLAYER_DISTANCE",
    "HOPG_5X5_LAYERS",
    "HOPG_5X5_REPEAT_XY",
    "HOPG_5X5_CELL_HEIGHT_ANGSTROM",
    "HOPG_5X5_VACUUM",
    "build_graphite_slab",
    "build_hopg_5x5_graphite_slab",
    "build_hopg_5x5_defected_graphite_slab",
    "build_defected_graphite_slab",
    "build_n_doped_graphite_slab",
    "build_graphene_slab",
    "build_monovacancy_graphene_slab",
    "make_graphene_surface_config",
    "make_graphite_surface_config",
    "make_hopg_5x5_graphite_surface_config",
    "make_hopg_5x5_defected_graphite_surface_config",
    "make_defected_graphite_surface_config",
    "make_n_doped_graphite_surface_config",
]
