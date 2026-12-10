"""Shared test helpers; re-exports selected names from tests.constants."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT

import tests.constants as _tc
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.db_stamp import is_scgo_db
from scgo.metadata.run_dir import get_run_directories, load_run_dir_record
from scgo.param_presets import get_ts_search_params
from scgo.system_types import SystemType

# Re-exported for `from tests.helpers import ...` (single source: _tc).
REPRODUCIBILITY_RTOL = _tc.REPRODUCIBILITY_RTOL
REPRODUCIBILITY_ATOL = _tc.REPRODUCIBILITY_ATOL
REPRODUCIBILITY_SEEDS = _tc.REPRODUCIBILITY_SEEDS
SMALL_SIZES = _tc.SMALL_SIZES
MEDIUM_SIZES = _tc.MEDIUM_SIZES
LARGE_SIZES = _tc.LARGE_SIZES
MIXED_COMPOSITIONS = _tc.MIXED_COMPOSITIONS
BATCH_TEST_SAMPLES = _tc.BATCH_TEST_SAMPLES
BATCH_TEST_SAMPLES_SLOW = _tc.BATCH_TEST_SAMPLES_SLOW
UNIQUENESS_THRESHOLD = _tc.UNIQUENESS_THRESHOLD
RNG_SEED_RANGE = _tc.RNG_SEED_RANGE
DIVERSITY_TEST_SAMPLES_SMALL = _tc.DIVERSITY_TEST_SAMPLES_SMALL
DIVERSITY_TEST_SAMPLES_MEDIUM = _tc.DIVERSITY_TEST_SAMPLES_MEDIUM
DIVERSITY_TEST_SAMPLES_LARGE = _tc.DIVERSITY_TEST_SAMPLES_LARGE
DIVERSITY_THRESHOLD_MIN = _tc.DIVERSITY_THRESHOLD_MIN
DIVERSITY_THRESHOLD_DEFAULT = _tc.DIVERSITY_THRESHOLD_DEFAULT
EMT_PT2_BOND_ANG = _tc.EMT_PT2_BOND_ANG
EMT_PT2_BOND_TOL_ANG = _tc.EMT_PT2_BOND_TOL_ANG
EMT_H2_BARRIER_EV = _tc.EMT_H2_BARRIER_EV
NN_DISTANCE_BAND = _tc.NN_DISTANCE_BAND
TS_FMAX_CONVERGED = _tc.TS_FMAX_CONVERGED
ADSORPTION_HEIGHT_TOLERANCE_ANG = _tc.ADSORPTION_HEIGHT_TOLERANCE_ANG
TEST_VACUUM_GAS = _tc.TEST_VACUUM_GAS
TEST_VACUUM_SLAB = _tc.TEST_VACUUM_SLAB
PT2_DIMER_POSITIONS = _tc.PT2_DIMER_POSITIONS
PT3_TRIANGLE_POSITIONS = _tc.PT3_TRIANGLE_POSITIONS


def oh_template() -> Atoms:
    return Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], pbc=False)


def water_c2v_atoms(*, vacuum: float | None = None) -> Atoms:
    """Idealized C2v water geometry used by point-group tests."""
    atoms = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ],
    )
    if vacuum is not None:
        atoms.center(vacuum=vacuum)
    return atoms


def build_pt111_slab(
    size=(2, 2, 2),
    vacuum: float | None = None,
    *,
    pbc: bool | tuple = True,
    orthogonal: bool = True,
):
    """Build a Pt(111) fcc slab for tests."""
    if vacuum is None:
        vacuum = TEST_VACUUM_SLAB
    slab = fcc111("Pt", size=size, vacuum=vacuum, orthogonal=orthogonal)
    slab.pbc = pbc
    return slab


def gas_fixture_atoms(
    symbols: str, positions, *, vacuum: float | None = None, attach_emt: bool = True
):
    """Centered gas-phase Atoms, optionally with EMT attached."""
    if vacuum is None:
        vacuum = TEST_VACUUM_GAS
    atoms = Atoms(symbols, positions=positions)
    atoms.center(vacuum=vacuum)
    if attach_emt:
        atoms.calc = EMT()
    return atoms


def emt_ts_search_kwargs(
    system_type: SystemType,
    *,
    surface_config=None,
    parallel: bool = False,
    torchsim: bool = False,
) -> dict:
    """Shared EMT TS kwargs used by runner/integration smoke tests."""
    kwargs = {
        **get_ts_search_params(
            system_type=system_type,
            surface_config=surface_config,
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_parallel_neb": parallel,
        "use_torchsim": torchsim,
    }
    return kwargs


def adsorbates_oh(*, n: int = 1) -> list[Atoms]:
    return [
        Atoms(
            "OH",
            positions=[[2.2 * i, 0.0, 0.0], [2.2 * i, 0.0, 0.96]],
            pbc=False,
        )
        for i in range(n)
    ]


PT_O_DISTANCE_ANG = _tc.PT_O_DISTANCE_ANG


class MockRelaxer:
    """Minimal batch relaxer for GA tests (returns indexed energies)."""

    def __init__(self, max_steps: int | None = None):
        self.max_steps = max_steps

    def relax_batch(self, batch: list[Atoms]):
        return [(float(i) * 0.1, a.copy()) for i, a in enumerate(batch)]


def positions_equal(a: Atoms, b: Atoms, tolerance: float = 1e-6) -> bool:
    """Check if two Atoms objects have the same positions within tolerance.

    Args:
        a: First Atoms object to compare
        b: Second Atoms object to compare
        tolerance: Maximum allowed difference in positions (default: 1e-6)

    Returns:
        True if positions are equal within tolerance, False otherwise

    Note:
        This function only compares positions, not other properties like
        chemical symbols, cell, or other attributes.
    """
    if len(a) != len(b):
        return False
    return np.allclose(a.get_positions(), b.get_positions(), atol=tolerance)


def create_paired_rngs(seed: int):
    """Create two RNGs with the same seed for reproducibility testing.

    Args:
        seed: Integer seed for both RNGs

    Returns:
        Tuple of (rng1, rng2) both initialized with the same seed
    """
    return np.random.default_rng(seed), np.random.default_rng(seed)


def assert_serial_parallel_offspring_equal(
    tmp_path: Any,
    *,
    seed: int,
    ga_kwargs: dict[str, Any],
    rtol: float = REPRODUCIBILITY_RTOL,
    atol: float = REPRODUCIBILITY_ATOL,
    n_jobs_parallel: int = 2,
    output_suffix_serial: str = "offspring_serial",
    output_suffix_parallel: str = "offspring_parallel",
) -> None:
    """Assert GA offspring are identical for serial vs parallel workers (fixed seed)."""
    from scgo.algorithms import ga_go
    from scgo.utils.rng_helpers import create_child_rng, ensure_rng

    def _child_rng():
        return create_child_rng(ensure_rng(seed))

    with isolated_workflow_cwd(tmp_path / output_suffix_serial):
        minima_serial = ga_go(
            output_dir=str(tmp_path / output_suffix_serial),
            rng=_child_rng(),
            n_jobs_offspring=1,
            **ga_kwargs,
        )

    with isolated_workflow_cwd(tmp_path / output_suffix_parallel):
        minima_parallel = ga_go(
            output_dir=str(tmp_path / output_suffix_parallel),
            rng=_child_rng(),
            n_jobs_offspring=n_jobs_parallel,
            **ga_kwargs,
        )

    assert compare_minima_lists(minima_serial, minima_parallel, rtol=rtol, atol=atol), (
        "Serial and parallel offspring must match for fixed seed"
    )


def assert_batch_init_reproducible(
    *,
    composition: list[str],
    n_structures: int,
    seed: int,
    n_jobs_multi: int,
    mode: str = "smart",
) -> None:
    """Assert batch initialization is identical for n_jobs=1 vs parallel workers."""
    from scgo.initialization import create_initial_cluster_batch

    rng_single, rng_multi = create_paired_rngs(seed)

    batch_single = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng_single,
        mode=mode,
        n_jobs=1,
    )
    batch_multi = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng_multi,
        mode=mode,
        n_jobs=n_jobs_multi,
    )

    assert len(batch_single) == len(batch_multi) == n_structures
    for a_single, a_multi in zip(batch_single, batch_multi, strict=True):
        np.testing.assert_allclose(
            a_single.get_positions(),
            a_multi.get_positions(),
            rtol=REPRODUCIBILITY_RTOL,
            atol=REPRODUCIBILITY_ATOL,
        )
        assert a_single.get_chemical_symbols() == a_multi.get_chemical_symbols()


@contextmanager
def isolated_workflow_cwd(run_dir: Path) -> Iterator[Path]:
    """Run a workflow from an empty directory so seed discovery ignores repo dbs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(run_dir)
    try:
        yield run_dir
    finally:
        os.chdir(previous)


@contextmanager
def seeded_globals(seed: int) -> Iterator[None]:
    """Seed Python and NumPy global RNGs; restore prior state on exit.

    Use only when ASE optimizers or legacy code paths consume global RNG state.
    Prefer explicit ``rng=`` arguments everywhere else.
    """
    import random

    py_state = random.getstate()
    np_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def compare_minima_lists(
    minima1,
    minima2,
    rtol=REPRODUCIBILITY_RTOL,
    atol=REPRODUCIBILITY_ATOL,
):
    """Compare two lists of minima (energy, atoms) tuples.

    Args:
        minima1: First list of (energy, atoms) tuples
        minima2: Second list of (energy, atoms) tuples
        rtol: Relative tolerance for energy comparison
        atol: Absolute tolerance for energy comparison

    Returns:
        True if lists are equal (order-independent), False otherwise
    """
    if len(minima1) != len(minima2):
        return False

    # Sort by energy to make comparison order-independent
    minima1_sorted = sorted(minima1, key=lambda x: x[0])
    minima2_sorted = sorted(minima2, key=lambda x: x[0])

    for (e1, a1), (e2, a2) in zip(minima1_sorted, minima2_sorted, strict=True):
        if not np.isclose(e1, e2, rtol=rtol, atol=atol):
            return False
        if not np.allclose(
            a1.get_positions(),
            a2.get_positions(),
            rtol=rtol,
            atol=atol,
        ):
            return False
        if not np.all(a1.get_atomic_numbers() == a2.get_atomic_numbers()):
            return False
    return True


def setup_test_atoms(atoms: Atoms, cell_size: float = 10.0, pbc: bool = False) -> Atoms:
    """Set up standard cell and pbc for test Atoms objects.

    Args:
        atoms: Atoms object to configure
        cell_size: Size of the cell (default: 10.0)
        pbc: Periodic boundary conditions (default: False)

    Returns:
        The same Atoms object with cell and pbc configured
    """
    atoms.set_cell([cell_size, cell_size, cell_size])
    atoms.set_pbc(pbc)
    return atoms


def create_test_atoms(
    composition: list[str] | str,
    *,
    positions: list[list[float]] | None = None,
    calc: Any = None,
    raw_score: float | None = None,
    trial: int | None = None,
    cell_size: float = 10.0,
    pbc: bool = False,
) -> Atoms:
    """Create test atoms with optional calculator and metadata.

    This is the unified factory for all test atom creation, consolidating
    create_atoms_with_calc() and create_atoms_with_info() functionality.

    Args:
        composition: Chemical composition (list or formula string)
        positions: Optional atom positions (uses defaults if None)
        calc: Optional calculator (uses EMT() if None and metadata provided)
        raw_score: Optional energy for metadata
        trial: Optional trial number for metadata
        cell_size: Cell size (default: 10.0)
        pbc: Periodic boundary conditions (default: False)

    Returns:
        Atoms object configured for testing
    """
    # Create atoms with positions if provided
    if positions is None:
        atoms = Atoms(composition)
    else:
        atoms = Atoms(composition, positions=positions)

    # Attach calculator if provided
    if calc is not None:
        atoms.calc = calc
    elif raw_score is not None or trial is not None:
        # If metadata provided but no calc, use EMT for consistency
        atoms.calc = EMT()

    # Set up test environment
    setup_test_atoms(atoms, cell_size=cell_size, pbc=pbc)

    # Stamp structure tags if provided
    if raw_score is not None or trial is not None:
        kwargs = {}
        if raw_score is not None:
            kwargs["raw_score"] = raw_score
        if trial is not None:
            kwargs["trial_id"] = trial
        set_tags(atoms, **kwargs)

    return atoms


def run_algorithm_reproducibility_test(
    algorithm_func: Callable,
    composition: list[str],
    seed: int,
    tmp_path: Any,
    algorithm_params: dict[str, Any],
    output_suffix_1: str = "run1",
    output_suffix_2: str = "run2",
) -> tuple[list, list]:
    """Run algorithm reproducibility test by executing twice with the same NumPy seed.

    SCGO algorithms consume only the explicit ``rng`` argument; callers should
    not rely on Python's global ``random`` module for reproducibility.

    Args:
        algorithm_func: The algorithm function to test (bh_go or ga_go)
        composition: Chemical composition list
        seed: Random seed for reproducibility
        tmp_path: Pytest tmp_path fixture for output directories
        algorithm_params: Parameters to pass to the algorithm function
        output_suffix_1: Suffix for first run output directory
        output_suffix_2: Suffix for second run output directory

    Returns:
        Tuple of (minima1, minima2) from the two runs

    Example:
        >>> minima1, minima2 = run_algorithm_reproducibility_test(
        ...     bh_go, ["Pt", "Pt", "Pt"], 123, tmp_path,
        ...     {"niter": 3, "dr": 0.2, "temperature": 0.01}
        ... )
    """
    from scgo.algorithms import ga_go
    from scgo.initialization import create_initial_cluster

    is_ga_function = algorithm_func is ga_go

    with seeded_globals(seed):
        rng1, _ = create_paired_rngs(seed)
        if is_ga_function:
            with isolated_workflow_cwd(tmp_path / output_suffix_1):
                minima1 = algorithm_func(
                    composition,
                    calculator=EMT(),
                    output_dir=str(tmp_path / output_suffix_1),
                    rng=rng1,
                    **algorithm_params,
                )
        else:
            atoms1 = create_initial_cluster(composition, rng=rng1)
            atoms1.calc = EMT()
            minima1 = algorithm_func(
                atoms1,
                output_dir=str(tmp_path / output_suffix_1),
                rng=rng1,
                **algorithm_params,
            )

    with seeded_globals(seed):
        _, rng2 = create_paired_rngs(seed)
        if is_ga_function:
            with isolated_workflow_cwd(tmp_path / output_suffix_2):
                minima2 = algorithm_func(
                    composition,
                    calculator=EMT(),
                    output_dir=str(tmp_path / output_suffix_2),
                    rng=rng2,
                    **algorithm_params,
                )
        else:
            atoms2 = create_initial_cluster(composition, rng=rng2)
            atoms2.calc = EMT()
            minima2 = algorithm_func(
                atoms2,
                output_dir=str(tmp_path / output_suffix_2),
                rng=rng2,
                **algorithm_params,
            )

    return minima1, minima2


def create_preparedb(
    atoms: Atoms,
    db_path: Path | str,
    *,
    population_size: int | None = None,
    **prepare_kwargs,
):
    """Create a PrepareDB instance for testing.

    This helper reduces duplication in database tests by extracting the common
    pattern of creating a PrepareDB with the correct stoichiometry.

    Args:
        atoms: Atoms object to use as simulation cell and for stoichiometry
        db_path: Path to the database file (Path or string)
        population_size: Optional population size forwarded to PrepareDB
        **prepare_kwargs: Any additional keyword args forwarded to PrepareDB

    Returns:
        PrepareDB instance configured for the given atoms

    Example:
        >>> db = create_preparedb(pt3_atoms, tmp_path / "test.db", population_size=10)
        >>> db.add_unrelaxed_candidate(test_atoms, description="test")
    """
    from ase_ga.data import PrepareDB

    all_atom_numbers = [int(num) for num in atoms.get_atomic_numbers()]
    prepare_args: dict[str, Any] = {
        "db_file_name": str(db_path),
        "simulation_cell": atoms,
        "stoichiometry": all_atom_numbers,
    }
    if population_size is not None:
        prepare_args["population_size"] = population_size
    prepare_args.update(prepare_kwargs)

    db = PrepareDB(**prepare_args)

    from scgo.database.registry import get_registry

    get_registry(Path(db_path).parent).register_database(
        Path(db_path), composition=list(atoms.symbols)
    )

    return db


def mark_test_minima_as_final(db_path: Path | str) -> None:
    """Mark all relaxed minima in a test DB as final_unique_minimum.

    TS runs require final-tagged minima from GO. Call this after add_relaxed_step
    in test fixtures that need run_transition_state_search to find minima.

    Uses ASE db.update() to keep index tables (number_key_values, etc.) in sync.
    Also adds scgo_metadata so DatabaseDiscovery.find_databases() includes this DB.

    Args:
        db_path: Path to the database file.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return

    # Use ASE db.update() so number_key_values and other index tables stay in sync
    import ase.db

    with ase.db.connect(str(db_path)) as conn:
        for row in conn.select(relaxed=1):
            conn.update(row.id, final_unique_minimum=1, final_rank=1)

    from scgo.metadata.db_stamp import stamp_db

    stamp_db(db_path)


# Distinct Cu–Cu distances for TS fixture DBs. Spaced enough that default
# uniqueness still keeps multiple endpoints, with EMT gaps under the default
# 2.0 eV energy_gap_threshold so pairing can run.
_CU2_TS_FIXTURE_BONDS_ANG: tuple[float, ...] = (2.0, 2.5, 2.8)


def create_cu2_ts_searches_dir(
    root: Path | str,
    *,
    n_minima: int = 3,
    run_name: str = "run_20260101_120000",
) -> Path:
    """Build ``{root}/Cu2_searches/{run_name}/candidates.db`` with final Cu2 minima.

    Returns the searches root (``…/Cu2_searches`` parent is ``root``; yield
    ``root`` from fixtures that pass ``output_dir`` to TS search).
    """
    from ase_ga.data import DataConnection

    if not 1 <= n_minima <= len(_CU2_TS_FIXTURE_BONDS_ANG):
        raise ValueError(
            f"n_minima must be in 1..{len(_CU2_TS_FIXTURE_BONDS_ANG)}, got {n_minima}"
        )

    root = Path(root)
    run_dir = root / "Cu2_searches" / run_name
    run_dir.mkdir(parents=True)
    db_path = run_dir / "candidates.db"
    db = create_preparedb(Atoms("Cu2"), db_path, population_size=20)

    for confid, bond in enumerate(_CU2_TS_FIXTURE_BONDS_ANG[:n_minima], start=1):
        atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]])
        atoms.center(vacuum=5.0)
        atoms.calc = EMT()
        set_tags(atoms, raw_score=-10.0)
        atoms.info["confid"] = confid
        db.add_unrelaxed_candidate(atoms, description=f"Cu2_{bond:.1f}")

    da = DataConnection(str(db_path))
    while da.get_number_of_unrelaxed_candidates() > 0:
        a = da.get_an_unrelaxed_candidate()
        a.calc = EMT()
        set_tags(a, raw_score=-a.get_potential_energy())
        da.add_relaxed_step(a)

    mark_test_minima_as_final(db_path)
    return root


def get_structure_signature(
    atoms: Atoms, *, precision: int = 6
) -> tuple[float, ...] | tuple[tuple[str, str, float], ...]:
    """Geometry signature for tests (delegates to production helper)."""
    from scgo.initialization.candidate_discovery import get_structure_signature as _sig

    return _sig(atoms, precision=precision)


def assert_cluster_valid(
    atoms: Atoms,
    expected_composition: list[str],
    min_distance_factor: float = _tc.MIN_DISTANCE_FACTOR_DEFAULT,
    connectivity_factor: float | None = None,
    check_connectivity: bool | None = None,
) -> None:
    """Assert that a cluster satisfies all standard invariants.

    This helper reduces duplication in tests by consolidating common validation
    patterns: composition match, connectivity, and no clashes.

    Args:
        atoms: Atoms object to validate
        expected_composition: Expected chemical composition list
        min_distance_factor: Minimum distance factor for clash checking
            (default: MIN_DISTANCE_FACTOR_DEFAULT, currently 0.4)
        connectivity_factor: Connectivity factor to use (default: None uses CONNECTIVITY_FACTOR)
        check_connectivity: Whether to check connectivity (default: None auto-detects from atom count)

    Raises:
        AssertionError: If any invariant is violated

    Example:
        >>> atoms = create_initial_cluster(["Pt", "Pt"], rng=rng)
        >>> assert_cluster_valid(atoms, ["Pt", "Pt"])
    """
    from scgo.initialization import is_cluster_connected
    from scgo.initialization.geometry_helpers import validate_cluster_structure
    from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
    from scgo.utils.helpers import get_composition_counts

    # Verify exact composition match
    assert get_composition_counts(
        atoms.get_chemical_symbols()
    ) == get_composition_counts(expected_composition), (
        f"Composition mismatch: expected {get_composition_counts(expected_composition)}, "
        f"got {get_composition_counts(atoms.get_chemical_symbols())}"
    )

    # Determine connectivity checking
    if connectivity_factor is None:
        connectivity_factor = CONNECTIVITY_FACTOR
    if check_connectivity is None:
        check_connectivity = len(atoms) > 1

    # Verify connectivity (for 2+ atoms)
    if check_connectivity:
        assert (
            is_cluster_connected(atoms, connectivity_factor=connectivity_factor) is True
        ), f"Cluster must be connected with connectivity_factor={connectivity_factor}"

    # Verify no clashes and connectivity via validate_cluster_structure
    is_valid, msg = validate_cluster_structure(
        atoms,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        check_clashes=True,
        check_connectivity=check_connectivity,
    )
    assert is_valid is True, f"Cluster validation failed: {msg}"


def assert_ts_result_valid(
    result: dict[str, Any],
    *,
    barrier_range: tuple[float, float] = EMT_H2_BARRIER_EV,
    require_interior_ts: bool = True,
) -> None:
    """Assert a NEB/TS result satisfies basic transition-state physics invariants."""
    barrier = result.get("barrier_height")
    assert barrier is not None, f"Missing barrier_height in result: {result}"
    lo, hi = barrier_range
    assert lo <= barrier <= hi, f"barrier_height {barrier} not in [{lo}, {hi}]"

    ts_energy = result.get("ts_energy")
    reactant_energy = result.get("reactant_energy")
    product_energy = result.get("product_energy")
    assert ts_energy is not None, f"Missing ts_energy in result: {result}"
    if reactant_energy is not None and product_energy is not None:
        assert ts_energy >= min(reactant_energy, product_energy) - 1e-6, (
            f"TS energy {ts_energy} below endpoint minimum "
            f"({reactant_energy}, {product_energy})"
        )

    if require_interior_ts:
        assert result.get("status") == "success", (
            f"Expected successful interior TS, got status={result.get('status')!r} "
            f"error={result.get('error')!r}"
        )
        ts_idx = result.get("ts_image_index")
        n_images = result.get("n_images")
        assert ts_idx is not None and n_images is not None
        # Images are [reactant] + n_images interiors + [product]; endpoints sit at
        # index 0 and n_images + 1, so the valid interior range is 1..n_images
        # (inclusive). A saddle on the last interior image (ts_idx == n_images) is
        # legitimate and must not be rejected.
        assert 0 < int(ts_idx) < int(n_images) + 1, (
            f"TS image index {ts_idx} not interior for n_images={n_images} "
            f"(valid range 1..{n_images})"
        )

    if result.get("neb_converged"):
        final_fmax = result.get("final_fmax")
        assert final_fmax is not None
        assert float(final_fmax) < TS_FMAX_CONVERGED, (
            f"final_fmax {final_fmax} >= {TS_FMAX_CONVERGED} despite neb_converged"
        )


def assert_nn_distances_in_band(
    atoms: Atoms,
    *,
    band: tuple[float, float] = NN_DISTANCE_BAND,
) -> None:
    """Assert each atom's nearest-neighbor distance is within a covalent-radii band."""
    from scgo.initialization.atomic_radii import get_covalent_radius

    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)
    if n_atoms < 2:
        return

    for i in range(n_atoms):
        ri = get_covalent_radius(symbols[i])
        best_j = None
        best_d = float("inf")
        for j in range(n_atoms):
            if i == j:
                continue
            d = atoms.get_distance(i, j, mic=True)
            if d < best_d:
                best_d = d
                best_j = j
        assert best_j is not None
        rj = get_covalent_radius(symbols[best_j])
        expected = ri + rj
        lo = band[0] * expected
        hi = band[1] * expected
        assert lo <= best_d <= hi, (
            f"NN distance {best_d:.3f} Å for {symbols[i]}-{symbols[best_j]} "
            f"outside [{lo:.3f}, {hi:.3f}] (expected sum radii {expected:.3f})"
        )


def assert_deposition_height_in_bounds(
    atoms: Atoms,
    slab: Atoms,
    h_min: float,
    h_max: float,
    *,
    n_slab: int,
    axis: int = 2,
    tolerance: float = ADSORPTION_HEIGHT_TOLERANCE_ANG,
    mobile_slice: slice | None = None,
) -> None:
    """Assert the deposited cluster's bottom gap lies in ``[h_min, h_max]``.

    Pass the window deposition sampled: the steric floor through the bond
    cutoff of the lowest cluster atom, intersected with
    ``adsorption_height_min`` / ``adsorption_height_max`` when those are set.
    Only ``min(mobile_z) - slab_top`` is checked. After GA or NEB, use
    :func:`assert_supported_cluster_binding`.
    """
    from scgo.surface.deposition import slab_surface_extreme

    slab_top = slab_surface_extreme(slab, axis, upper=True)
    positions = atoms.get_positions()
    mobile_positions = (
        positions[mobile_slice] if mobile_slice is not None else positions[n_slab:]
    )
    assert len(mobile_positions) > 0, "No mobile atoms to check"

    bottom_gap = float(np.min(mobile_positions[:, axis]) - slab_top)
    assert h_min - tolerance <= bottom_gap <= h_max + tolerance, (
        f"Deposition bottom gap {bottom_gap:.3f} Å not in [{h_min}, {h_max}] "
        f"± {tolerance}"
    )
    # No mobile atom may be buried below the slab top (the sampler never does
    # this; a violation means a placement/relaxation regression).
    assert bottom_gap >= -1e-6, (
        f"Bottom-most mobile atom is {abs(bottom_gap):.3f} Å below slab top (buried)"
    )


def assert_supported_cluster_binding(
    atoms: Atoms,
    surface_config,
    *,
    n_core_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    connectivity_factor: float | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    enforce_adsorbate_subgraph_integrity: bool = True,
) -> None:
    """Assert a relaxed slab+cluster remains chemisorbed and geometrically valid.

    Checks surface contact, no penetration below the slab top, connectivity,
    and (when fragment lengths are given) adsorbate fragment integrity.
    """
    from scgo.surface.validation import validate_supported_cluster_deposit
    from scgo.system_types import StructureValidationPolicy

    validation = StructureValidationPolicy(
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
    )
    if connectivity_factor is not None:
        ok, msg = validate_supported_cluster_deposit(
            atoms,
            len(surface_config.slab),
            surface_normal_axis=surface_config.surface_normal_axis,
            use_mic=surface_config.comparator_use_mic,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            validation=validation,
            connectivity_factor=connectivity_factor,
        )
    else:
        ok, msg = validate_supported_cluster_deposit(
            atoms,
            len(surface_config.slab),
            surface_normal_axis=surface_config.surface_normal_axis,
            use_mic=surface_config.comparator_use_mic,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            validation=validation,
        )
    assert ok, msg


def assert_pt_o_distance_reasonable(
    atoms: Atoms,
    pt_idx: int,
    o_idx: int,
    *,
    lo: float = PT_O_DISTANCE_ANG[0],
    hi: float = PT_O_DISTANCE_ANG[1],
) -> None:
    """Assert Pt-O separation is within a chemically reasonable window."""
    d = atoms.get_distance(pt_idx, o_idx, mic=True)
    assert lo <= d <= hi, f"Pt-O distance {d:.3f} Å outside [{lo}, {hi}]"


def assert_run_id_persisted(atoms: Atoms, expected_run_id: str) -> None:
    """Assert ``run_id`` is present in ``atoms.info['key_value_pairs']``."""
    kv_run = get_tag(atoms, "run_id")
    assert kv_run == expected_run_id, (
        f"run_id not persisted (expected={expected_run_id!r}); "
        f"key_value_pairs.run_id={kv_run!r}"
    )


def assert_e2e_output_db(
    output_dir: Path | str, *, expect_final_tag: bool = False
) -> list[Path]:
    """Assert GO/TS wrote at least one ASE database under ``output_dir``."""
    root = Path(output_dir)
    db_files = sorted(root.glob("**/*.db"))
    assert db_files, f"No database files found under {root}"
    if expect_final_tag:
        assert_db_final_row(str(db_files[0]), None, expect_final_id=True)
    return db_files


def assert_e2e_run_artifacts(
    output_dir: Path | str,
    *,
    atoms: Atoms | None = None,
) -> None:
    """Assert run-dir metadata.json and at least one SCGO-stamped ``*.db``.

    Searches recursively so ``run_go_ts`` campaign roots (``*_searches/run_*``)
    are covered. When *atoms* carries a ``run_id`` tag, require that id to match
    a loaded run-dir record under *output_dir*.
    """
    root = Path(output_dir)
    run_dirs = get_run_directories(root)
    if not run_dirs:
        # Campaign roots nest runs under {path_key}_searches/.
        run_dirs = []
        for searches in root.glob("*_searches"):
            if searches.is_dir():
                run_dirs.extend(get_run_directories(searches))
    if not run_dirs:
        # Last resort: any run_* with metadata.json under the tree.
        for meta in root.glob("**/run_*/metadata.json"):
            run_dirs.append(str(meta.parent))
        run_dirs = sorted(set(run_dirs))
    assert run_dirs, f"No run_* directories with metadata.json under {root}"
    records = []
    for run_dir in run_dirs:
        record = load_run_dir_record(run_dir)
        assert record is not None, f"Failed to load run-dir record from {run_dir}"
        records.append(record)

    db_files = assert_e2e_output_db(root)
    assert any(is_scgo_db(p) for p in db_files), (
        f"No SCGO-stamped database under {root}; found {db_files}"
    )

    if atoms is None:
        return
    run_id = get_tag(atoms, "run_id")
    if run_id is None:
        return
    assert any(r.run_id == run_id for r in records), (
        f"atoms run_id={run_id!r} not found in run-dir records under {root}"
    )


def assert_minima_structurally_valid(
    minima: list[tuple[float, Atoms]],
    *,
    expected_n_atoms: int,
) -> None:
    """Per-entry structural validation for a ``(energy, Atoms)`` minima list.

    Catches "easy pass" bars that only check ``isinstance(list)`` / ``len >= 1``
    by asserting every entry is a finite, correctly sized, finite-positioned
    structure with a finite energy.
    """
    assert minima, "Expected at least one minimum"
    for energy, atoms in minima:
        assert np.isfinite(energy), "Minimum energy must be finite"
        assert isinstance(atoms, Atoms), "Minimum must be an Atoms object"
        assert len(atoms) == expected_n_atoms, (
            f"Expected {expected_n_atoms} atoms, got {len(atoms)}"
        )
        assert np.all(np.isfinite(atoms.get_positions())), (
            "Minimum positions must be finite"
        )


def assert_e2e_minima_list(
    minima: list[tuple[float, Atoms]],
    *,
    expected_n_atoms: int,
    output_dir: Path | str | None = None,
    expect_final_tag: bool = False,
    expect_xyz_export: bool = False,
) -> Atoms:
    """Strict bars for a ``run_go`` minima list."""
    assert minima, "Expected at least one minimum"
    assert all(np.isfinite(energy) for energy, _atoms in minima)
    _energy, best = minima[0]
    assert len(best) == expected_n_atoms, (
        f"Expected {expected_n_atoms} atoms, got {len(best)}"
    )
    if output_dir is not None:
        root = Path(output_dir)
        assert_e2e_run_artifacts(root, atoms=best)
        if expect_final_tag:
            assert_db_final_row(
                str(assert_e2e_output_db(root)[0]), None, expect_final_id=True
            )
        if expect_xyz_export:
            xyz_files = list((root / "final_unique_minima").glob("*.xyz"))
            assert xyz_files, (
                f"No XYZ minima exported under {root / 'final_unique_minima'}"
            )
    return best


# Error substrings that mean the TS stage was silently degraded rather than
# legitimately unable to find a saddle: the GPU ran out of memory (or the fused
# NEB force batch otherwise never ran), so the band produced nothing. A green CI
# run that contains these is a regression, not a pass.
TS_DEGRADED_ERROR_MARKERS = (
    "out of memory",
    "outofmemory",
    "batched force evaluation",
    "neb not processed",
)


def ts_result_degraded_reason(result: dict[str, Any]) -> str | None:
    """Return the degradation marker found in ``result``'s error, else ``None``."""
    error = str(result.get("error") or "").lower()
    if not error:
        return None
    for marker in TS_DEGRADED_ERROR_MARKERS:
        if marker in error:
            return marker
    return None


def ts_band_is_barrierless_endpoint(result: dict[str, Any]) -> bool:
    """True when a converged NEB band peaks at an endpoint (no interior saddle).

    This is the signature of a *barrierless* reaction: the energy rises
    monotonically to the product, so the product itself is the local maximum and
    there is no interior transition state. It is legitimate chemistry (some MLIP
    PESs, e.g. MACE-MP for certain adsorbate paths, are monotonic to the
    product) and must be distinguished from a band that OOM'd, never ran, or
    failed to converge — those are caught by the trial-of-fire degradation guard.
    """
    if result.get("status") != "failed":
        return False
    final_fmax = result.get("final_fmax")
    if final_fmax is None or not (
        np.isfinite(float(final_fmax)) and float(final_fmax) < TS_FMAX_CONVERGED
    ):
        return False
    ts_idx = result.get("ts_image_index")
    n_images = result.get("n_images")
    if ts_idx is None or n_images is None:
        return False
    # ``images`` is [reactant] + [n_images interiors] + [product]; the endpoints
    # sit at index 0 and index n_images + 1.
    return int(ts_idx) in (0, int(n_images) + 1)


def assert_e2e_go_ts_summary(
    summary: dict[str, Any],
    *,
    expected_formula: str,
    expected_mobile_atoms: int,
    output_dir: Path | str | None = None,
    surface_config=None,
    n_core_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    connectivity_factor: float | None = None,
    check_supported_binding: bool = False,
    require_ts_candidates: bool = False,
    expect_zero_ts: bool = False,
    barrier_range: tuple[float, float] | None = None,
    require_interior_ts: bool = True,
    require_ts_success: bool = True,
) -> Atoms:
    """Strict bars for a public ``run_go_ts`` summary dict.

    ``require_ts_candidates=True`` is the "trial of fire" mode used by the GPU
    example matrix for surface systems. It refuses any OOM / never-ran band (the
    silent-swap regression guard) and, when ``require_ts_success=True`` (the
    default), additionally demands at least one *successful* saddle (or a
    fully-converged *barrierless* reaction whose every band peaks at an
    endpoint). ``require_ts_success=False`` relaxes only the "must find a
    saddle" demand for system types that are genuinely stochastic under the
    low-effort CI budget (e.g. heavy adsorbate/surface cases on a 16 GB T4),
    while the degradation guard stays strict so a dropped band still fails. Cases
    whose CI budget legitimately leaves no on-disk pairs (gas examples) keep
    ``require_ts_candidates=False`` and only get the structural checks below.
    """
    assert isinstance(summary, dict)
    for key in (
        "formula",
        "minima_by_formula",
        "ts_results",
        "ts_total_count",
        "ts_success_count",
    ):
        assert key in summary, f"Missing summary key {key!r}"

    assert summary["formula"] == expected_formula
    minima = summary["minima_by_formula"][expected_formula]
    n_slab = len(surface_config.slab) if surface_config is not None else 0
    best = assert_e2e_minima_list(
        minima,
        expected_n_atoms=n_slab + expected_mobile_atoms,
        output_dir=output_dir,
        expect_final_tag=False,
    )

    if check_supported_binding:
        assert surface_config is not None
        assert_supported_cluster_binding(
            best,
            surface_config,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            connectivity_factor=connectivity_factor,
        )

    ts_results = summary.get("ts_results") or []
    if expect_zero_ts:
        assert summary["ts_total_count"] == 0
        assert summary["ts_success_count"] == 0
        assert ts_results == []
        return best

    assert "ts_total_count" in summary
    assert isinstance(summary["ts_total_count"], int)
    if require_ts_candidates:
        # The degradation guard is *always* strict: a pair count alone cannot
        # distinguish "searched and found a saddle" from "every band OOM'd and
        # was dropped". Reject any OOM / never-ran band so a silent GPU
        # regression cannot ship a green run, independent of require_ts_success.
        degraded = [
            (result.get("pair_id"), reason, result.get("error"))
            for result in ts_results
            if (reason := ts_result_degraded_reason(result)) is not None
        ]
        assert not degraded, (
            f"TS stage silently degraded (OOM / band never ran): {degraded}"
        )
        if require_ts_success:
            assert summary["ts_total_count"] >= 1
            assert ts_results, "Expected TS result dicts"
            # Demand at least one interior saddle, OR a fully-converged
            # *barrierless* reaction (every band peaks at an endpoint, i.e. the
            # product is the local maximum and no interior saddle exists).
            # MACE-MP in particular yields monotonic-to-product paths for some
            # adsorbate systems; that is legitimate chemistry, not a
            # silently-dropped band, so it must not fail the trial of fire. The
            # degradation guard above still rejects OOM / never-ran bands.
            if not summary["ts_success_count"] >= 1:
                barrierless = all(
                    ts_band_is_barrierless_endpoint(r) for r in ts_results
                )
                assert barrierless, (
                    "Expected at least one successful transition state, got "
                    f"{summary['ts_success_count']} of "
                    f"{summary['ts_total_count']} pairs; "
                    f"statuses={[r.get('status') for r in ts_results]}, "
                    f"errors={[r.get('error') for r in ts_results]}"
                )

    for result in ts_results:
        assert isinstance(result, dict)
        assert "pair_id" in result
        assert "status" in result
        if result.get("status") != "success":
            continue
        if barrier_range is not None:
            assert_ts_result_valid(
                result,
                barrier_range=barrier_range,
                require_interior_ts=require_interior_ts,
            )
        else:
            barrier = result.get("barrier_height")
            assert barrier is not None
            assert np.isfinite(float(barrier))
    return best


def assert_db_final_row(db_path, expected_run_id, expect_final_id=True):
    """Assert at least one `systems` row is tagged as a final unique minimum.

    SCGO-created ASE databases store these flags in ``key_value_pairs`` JSON.
    If `expected_run_id` is not None, asserts at least one final-tagged row has
    ``run_id == expected_run_id`` in that JSON. If `expect_final_id` is True,
    asserts a tagged row contains a non-empty ``final_id`` value.
    """
    import json
    import sqlite3

    dbp = str(db_path)
    with sqlite3.connect(dbp) as conn:
        cur = conn.cursor()
        cur.execute("SELECT key_value_pairs FROM systems")
        rows = cur.fetchall()
        assert rows, "No rows found in DB"

        found_final = False
        found_runid_exact = False
        for (kvp_json,) in rows:
            kvp = json.loads(kvp_json) if kvp_json else {}

            if not kvp.get("final_unique_minimum"):
                continue

            found_final = True

            run_in_row = kvp.get("run_id")
            if expected_run_id is not None and run_in_row == expected_run_id:
                found_runid_exact = True

            if expect_final_id:
                final_id = kvp.get("final_id")
                assert final_id, "final_id not persisted for tagged final minima"

    assert found_final is True, "No final_unique_minimum flag found in database rows"
    if expected_run_id is not None:
        assert found_runid_exact is True, (
            f"No row with final_unique_minimum and expected run_id={expected_run_id!r}"
        )


def validate_structure_with_diagnostics(
    atoms: Atoms,
    min_distance_factor: float | None = None,
    connectivity_factor: float | None = None,
    context: str = "",
) -> None:
    """Validate structure and provide detailed diagnostics on failure.

    This helper reduces duplication in tests by consolidating validation
    with diagnostic information.

    Args:
        atoms: Atoms object to validate
        min_distance_factor: Minimum distance factor for clash checking
            (default: None uses MIN_DISTANCE_FACTOR_DEFAULT)
        connectivity_factor: Connectivity factor to use
            (default: None uses CONNECTIVITY_FACTOR)
        context: Optional context string for error messages

    Raises:
        pytest.fail: If validation fails, with detailed diagnostics
    """
    from scgo.initialization import get_structure_diagnostics
    from scgo.initialization.geometry_helpers import (
        _should_check_connectivity,
        validate_cluster_structure,
    )
    from scgo.initialization.initialization_config import (
        CONNECTIVITY_FACTOR,
        MIN_DISTANCE_FACTOR_DEFAULT,
    )

    if len(atoms) == 0:
        return  # Empty structures are trivially valid

    if min_distance_factor is None:
        min_distance_factor = MIN_DISTANCE_FACTOR_DEFAULT
    if connectivity_factor is None:
        connectivity_factor = CONNECTIVITY_FACTOR

    is_valid, error_msg = validate_cluster_structure(
        atoms,
        min_distance_factor,
        connectivity_factor,
        check_clashes=True,
        check_connectivity=_should_check_connectivity(atoms, uses_surface=False),
    )

    if not is_valid:
        diagnostics = get_structure_diagnostics(
            atoms, min_distance_factor, connectivity_factor
        )
        import pytest

        pytest.fail(
            f"Structure validation failed{' (' + context + ')' if context else ''}: "
            f"{error_msg}\n"
            f"Diagnostics: {diagnostics.summary}"
        )


def run_batch_connectivity_test(
    composition: list[str],
    mode: str,
    n_atoms: int,
    rng: np.random.Generator,
    create_atoms_func: Callable[[list[str], str, np.random.Generator], Atoms],
    n_samples: int = BATCH_TEST_SAMPLES,
    uniqueness_threshold: float = UNIQUENESS_THRESHOLD,
    connectivity_factor: float | None = None,
    composition_label: str = "",
) -> None:
    """Run batch connectivity test with uniqueness check.

    This helper reduces duplication in batch connectivity tests by consolidating
    the common pattern of generating multiple samples, checking connectivity,
    and verifying uniqueness.

    Args:
        composition: Target chemical composition
        mode: Initialization mode name (for error messages)
        n_atoms: Expected number of atoms
        rng: Random number generator used to draw per-sample seeds
        create_atoms_func: Function that creates atoms: (comp, mode, rng) -> Atoms
        n_samples: Number of samples to generate (default: BATCH_TEST_SAMPLES)
        uniqueness_threshold: Minimum uniqueness ratio (default: UNIQUENESS_THRESHOLD)
        connectivity_factor: Connectivity factor to use (default: None uses CONNECTIVITY_FACTOR)
        composition_label: Label for composition type in error messages (e.g., "bimetallic")

    Raises:
        pytest.fail: If connectivity or uniqueness checks fail
    """
    import pytest

    from scgo.initialization import is_cluster_connected
    from scgo.initialization.geometry_helpers import analyze_disconnection
    from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
    from scgo.utils.helpers import get_composition_counts

    if connectivity_factor is None:
        connectivity_factor = CONNECTIVITY_FACTOR

    seeds = [int(rng.integers(*RNG_SEED_RANGE)) for _ in range(n_samples)]

    failures = []
    signatures = []

    for i, seed in enumerate(seeds):
        sample_rng = np.random.default_rng(seed)
        atoms = create_atoms_func(composition, mode, sample_rng)

        assert len(atoms) == n_atoms, f"Sample {i}: Size mismatch"
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(composition), f"Sample {i}: Composition mismatch"

        is_connected = is_cluster_connected(
            atoms, connectivity_factor=connectivity_factor
        )
        if not is_connected:
            (
                suggested_factor,
                analysis_msg,
            ) = analyze_disconnection(atoms, connectivity_factor)
            failures.append(
                {
                    "sample": i,
                    "suggested_factor": suggested_factor,
                    "analysis": analysis_msg,
                }
            )

        signature = get_structure_signature(atoms)
        signatures.append(signature)

    unique_signatures = set(signatures)
    uniqueness_ratio = len(unique_signatures) / n_samples

    if failures:
        failure_summary = "\n".join(
            [
                f"  Sample {f['sample']}: "
                f"suggested_factor={f['suggested_factor']:.2f}, {f['analysis']}"
                for f in failures
            ]
        )
        comp_label_str = f" {composition_label}" if composition_label else ""
        pytest.fail(
            f"Found {len(failures)}/{n_samples} disconnected{comp_label_str} clusters "
            f"in {mode} mode batch test (n_atoms={n_atoms}). "
            f"Failures:\n{failure_summary}"
        )

    assert uniqueness_ratio >= uniqueness_threshold, (
        f"Insufficient uniqueness{(' for ' + composition_label) if composition_label else ''}: "
        f"only {len(unique_signatures)}/{n_samples} "
        f"({uniqueness_ratio:.1%}) unique structures in {mode} mode batch test"
    )


def _make_minima_atoms(raw_score: float, run_id: str) -> Atoms:
    """Create a Pt atom with the metadata required by ``filter_unique_minima``."""
    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.info = {"key_value_pairs": {"raw_score": raw_score, "run_id": run_id}}
    return atoms


def _pt3_with_calc() -> tuple[Atoms, Any]:
    """Return a Pt3 cluster with an attached EMT calculator."""
    atoms = Atoms(
        "Pt3",
        positions=PT3_TRIANGLE_POSITIONS,
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    calc = EMT()
    atoms.calc = calc
    return atoms, calc


@contextmanager
def capture_logger_records(logger_name: str) -> Iterator[list[Any]]:
    """Attach a NOTSET handler to ``logger_name`` and yield captured LogRecords."""
    import logging

    class _RecordListHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__(level=logging.NOTSET)
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    target_logger = logging.getLogger(logger_name)
    handler = _RecordListHandler()
    target_logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        target_logger.removeHandler(handler)


def final_minima_kvp(
    score: float,
    run_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Standard ASE DB key-value pairs for a final unique minimum row."""
    kvp: dict[str, Any] = {
        "raw_score": score,
        "final_unique_minimum": 1,
        "final_rank": 1,
    }
    if run_id is not None:
        kvp["run_id"] = run_id
    kvp.update(extra)
    return kvp


def expected_case_formula(case: Any) -> str:
    """Resolve expected output formula/name for a runner integration test case."""
    from scgo.utils.helpers import get_cluster_formula

    if getattr(case, "expected_formula", None) is not None:
        return str(case.expected_formula)
    if case.composition:
        symbols = list(case.composition)
        if getattr(case, "adsorbates", None) is not None:
            for ads in case.adsorbates:
                symbols.extend(ads.get_chemical_symbols())
        return get_cluster_formula(symbols)
    if getattr(case, "surface_config", None) is not None:
        return case.surface_config.name or "surface"
    return ""
