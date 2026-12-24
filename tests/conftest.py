"""Shared pytest fixtures for the SCGO test suite."""

import contextlib
import logging
import os
import warnings
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from scgo.surface.config import SurfaceSystemConfig
from tests.helpers import (
    PT2_DIMER_POSITIONS,
    PT3_TRIANGLE_POSITIONS,
    TEST_VACUUM_GAS,
    TEST_VACUUM_SLAB,
    build_pt111_slab,
    create_test_atoms,
    gas_fixture_atoms,
)


def _molsymm_importable() -> bool:
    try:
        import molsymm  # noqa: F401
    except ImportError:
        return False
    return True


def _available_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def pytest_runtest_setup(item):
    if item.get_closest_marker("requires_cuda"):
        try:
            import torch
        except ImportError:
            pytest.skip("PyTorch not installed")

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    if item.get_closest_marker("requires_multicore") and _available_cpu_count() < 2:
        pytest.skip("Requires >=2 CPUs")
    if item.get_closest_marker("requires_molsymm") and not _molsymm_importable():
        pytest.skip("libmolsymm (molsymm) is not importable")
    if item.get_closest_marker("requires_mace"):
        pytest.importorskip("mace")
        pytest.importorskip("torch_sim")
    if item.get_closest_marker("requires_upet"):
        pytest.importorskip("upet")
        pytest.importorskip("metatomic_torchsim")
        pytest.importorskip("torch_sim")
    if item.get_closest_marker("requires_uma"):
        pytest.importorskip("fairchem.core")
        pytest.importorskip("torch_sim")


_TRACKED_LOGGERS: tuple[str, ...] = (
    "ase",
    "ase.calculators",
    "ase.optimize",
    "torch",
    "torch_sim",
    "mace",
    "tqdm",
    "urllib3",
    "requests",
    "numpy",
    "scipy",
    "matplotlib",
    "pandas",
    "h5py",
    "netCDF4",
    "filelock",
    "py.warnings",
)


@pytest.fixture(autouse=True)
def _isolate_test_cwd(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Run every test in an empty per-test cwd so repo DBs never leak into discovery."""
    cwd_dir = tmp_path_factory.mktemp("scgo_cwd")
    with contextlib.chdir(cwd_dir):
        yield


@pytest.fixture(autouse=True)
def _restore_logging_and_warnings_state() -> Iterator[None]:
    """Restore root/third-party logging and warnings state after every test."""
    root_logger = logging.getLogger()
    orig_root_level = root_logger.level
    orig_root_handlers = list(root_logger.handlers)
    orig_showwarning = warnings.showwarning
    orig_filters = list(warnings.filters)

    orig_levels = {name: logging.getLogger(name).level for name in _TRACKED_LOGGERS}
    orig_logger_filters = {
        name: list(logging.getLogger(name).filters) for name in _TRACKED_LOGGERS
    }
    orig_propagate = {
        name: logging.getLogger(name).propagate for name in _TRACKED_LOGGERS
    }

    try:
        yield
    finally:
        for handler in list(root_logger.handlers):
            if handler not in orig_root_handlers:
                handler.close()
        root_logger.setLevel(orig_root_level)
        root_logger.handlers[:] = orig_root_handlers
        for name in _TRACKED_LOGGERS:
            lg = logging.getLogger(name)
            lg.setLevel(orig_levels[name])
            lg.filters[:] = orig_logger_filters[name]
            lg.propagate = orig_propagate[name]
        warnings.showwarning = orig_showwarning
        cast(list[Any], warnings.filters)[:] = orig_filters


@pytest.fixture(scope="function")
def rng():
    """Provide a fixed RNG for reproducible tests.

    Function scope ensures each test gets a fresh RNG instance,
    preventing race conditions in parallel/multiprocess test runs.
    """
    return np.random.default_rng(42)


@pytest.fixture
def default_rel_tol():
    """Default relative tolerance for floating point comparisons in tests."""
    return 1e-6


@pytest.fixture
def pt3_atoms():
    """Create a simple Pt3 cluster for testing."""
    return create_test_atoms("Pt3", positions=PT3_TRIANGLE_POSITIONS)


@pytest.fixture
def au2pt2_atoms():
    """Create a bimetallic Au2Pt2 cluster for testing."""
    return create_test_atoms(
        "Au2Pt2",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]],
    )


@pytest.fixture
def pt4_tetrahedron():
    """Create a Pt4 tetrahedron for testing."""
    return create_test_atoms(
        "Pt4",
        positions=[
            [0, 0, 0],
            [2.5, 0, 0],
            [1.25, 2.165, 0],  # sqrt(3)/2 * 2.5
            [1.25, 0.721, 2.357],  # sqrt(2/3) * 2.5
        ],
    )


@pytest.fixture
def pt2_atoms():
    """Create a simple Pt2 dimer for testing."""
    return create_test_atoms("Pt2", positions=PT2_DIMER_POSITIONS)


@pytest.fixture
def pt_slab_small():
    """Small Pt(111) slab for adsorbate-on-surface tests."""
    return build_pt111_slab(size=(2, 2, 2), vacuum=TEST_VACUUM_SLAB, pbc=True)


@pytest.fixture
def surface_config_pt111(pt_slab_small):
    """Standard Pt(111) surface config used across surface GA tests."""
    return SurfaceSystemConfig(
        slab=pt_slab_small,
        adsorption_height_min=1.6,
        adsorption_height_max=2.2,
        fix_all_slab_atoms=True,
        comparator_use_mic=False,
        max_placement_attempts=400,
    )


@pytest.fixture
def minimal_ga_kwargs():
    """Minimal GA parameters for fast smoke tests."""
    return {
        "niter": 2,
        "population_size": 4,
        "offspring_fraction": 0.5,
        "niter_local_relaxation": 50,
        "n_jobs_population_init": 1,
        "early_stopping_niter": 0,
    }


@pytest.fixture
def h2_reactant():
    """H2 molecule at equilibrium distance (~0.74 Å)."""
    return gas_fixture_atoms("H2", [[0, 0, 0], [0.74, 0, 0]], vacuum=TEST_VACUUM_GAS)


@pytest.fixture
def h2_product():
    """H2 molecule stretched to ~1.5 Å (higher energy)."""
    return gas_fixture_atoms("H2", [[0, 0, 0], [1.5, 0, 0]], vacuum=TEST_VACUUM_GAS)


@pytest.fixture
def li2_isomer1():
    """Li2 cluster - linear configuration."""
    return gas_fixture_atoms("Li2", [[0, 0, 0], [3.0, 0, 0]], vacuum=TEST_VACUUM_GAS)


@pytest.fixture
def li2_isomer2():
    """Li2 cluster - rotated configuration."""
    return gas_fixture_atoms("Li2", [[0, 0, 0], [2.1, 2.1, 0]], vacuum=TEST_VACUUM_GAS)


@pytest.fixture
def cu3_triangle():
    """Cu3 equilateral triangle."""
    d = 2.5  # Cu-Cu distance
    positions = [
        [0, 0, 0],
        [d, 0, 0],
        [d / 2, d * np.sqrt(3) / 2, 0],
    ]
    return gas_fixture_atoms("Cu3", positions, vacuum=TEST_VACUUM_GAS)


@pytest.fixture
def cu3_linear():
    """Cu3 linear chain."""
    d = 2.5
    return gas_fixture_atoms(
        "Cu3", [[0, 0, 0], [d, 0, 0], [2 * d, 0, 0]], vacuum=TEST_VACUUM_GAS
    )


@pytest.fixture
def cu3_bent():
    """Cu3 bent chain."""
    return gas_fixture_atoms(
        "Cu3", [[0, 0, 0], [2.5, 0, 0], [2.5, 2.5, 0]], vacuum=TEST_VACUUM_GAS
    )


@pytest.fixture
def ir4_tetrahedron():
    """Ir4 regular tetrahedron."""
    d = 2.7
    positions = [
        [0.0, 0.0, 0.0],
        [d, 0.0, 0.0],
        [d / 2, d * np.sqrt(3) / 2, 0.0],
        [d / 2, d / (2 * np.sqrt(3)), d * np.sqrt(2.0 / 3.0)],
    ]
    return gas_fixture_atoms("Ir4", positions, vacuum=8.0, attach_emt=False)


@pytest.fixture
def ir4_tetrahedron_atom_swapped():
    """Ir4 tetrahedron with two atoms swapped.

    A label swap of a *regular* tetrahedron is the same minimum up to atom
    permutation: canonical endpoint alignment (fingerprint + Kabsch + spatial
    rematch) maps it onto the reactant geometry exactly, so every interpolation
    of this pair yields identical images and ``validate_initial_neb_path``
    rejects it as degenerate. Used to pin that rejection.
    """
    d = 2.7
    positions = [
        [d, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [d / 2, d / (2 * np.sqrt(3)), d * np.sqrt(2.0 / 3.0)],
        [d / 2, d * np.sqrt(3) / 2, 0.0],
    ]
    return gas_fixture_atoms("Ir4", positions, vacuum=8.0, attach_emt=False)


@pytest.fixture
def empty_atoms():
    """Create an empty Atoms object for testing."""
    return create_test_atoms("")


@pytest.fixture
def single_atom():
    """Create a single Pt atom for testing."""
    return create_test_atoms("Pt", positions=[[0, 0, 0]])


@pytest.fixture
def pt2_with_calc():
    """Create a Pt2 dimer with EMT calculator attached."""
    return create_test_atoms("Pt2", positions=PT2_DIMER_POSITIONS, calc=EMT())


@pytest.fixture
def pt3_with_calc():
    """Create a Pt3 cluster with EMT calculator attached."""
    return create_test_atoms("Pt3", positions=PT3_TRIANGLE_POSITIONS, calc=EMT())


@pytest.fixture
def test_database(tmp_path):
    """Create a temporary database with sample structures.

    Provides a database path with pre-populated test structures:
    - Pt2 dimer (energy=-10.0)
    - Pt3 triangle (energy=-15.0)
    - Au2 dimer (energy=-8.0)
    """
    from ase.db import connect

    db_path = tmp_path / "test.db"
    with connect(str(db_path)) as db:
        pt2 = Atoms("Pt2", positions=PT2_DIMER_POSITIONS)
        db.write(
            pt2,
            relaxed=True,
            key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
            gaid=1,
        )

        pt3 = Atoms("Pt3", positions=PT3_TRIANGLE_POSITIONS)
        db.write(
            pt3,
            relaxed=True,
            key_value_pairs={"raw_score": -15.0, "final_unique_minimum": True},
            gaid=2,
        )

        au2 = Atoms("Au2", positions=[[0, 0, 0], [2.8, 0, 0]])
        db.write(
            au2,
            relaxed=True,
            key_value_pairs={"raw_score": -8.0, "final_unique_minimum": True},
            gaid=3,
        )

    from scgo.metadata.db_stamp import stamp_db

    stamp_db(db_path)
    return str(db_path)


def _needs_initialization_cache_isolation(request: pytest.FixtureRequest) -> bool:
    """Return True when a test is likely to depend on clean initialization caches."""
    node = request.node
    return (
        node.get_closest_marker("requires_cache_isolation") is not None
        or node.get_closest_marker("reproducibility") is not None
    )


@pytest.fixture(autouse=True)
def clear_initialization_caches(request: pytest.FixtureRequest):
    """Clear expensive initialization caches only for isolation-sensitive tests."""
    if not _needs_initialization_cache_isolation(request):
        yield
        return

    from scgo.cluster_adsorbate.sites import clear_surface_site_cache
    from scgo.database.cache import get_global_cache
    from scgo.initialization import geometry_helpers
    from scgo.initialization.atomic_radii import clear_atomic_radii_cache
    from scgo.initialization.initialization_config import _COMPOSITION_CACHE_NS
    from scgo.initialization.steric_scoring import clear_steric_blmin_cache
    from scgo.initialization.templates import _TEMPLATE_ROTATIONS_CACHE_NS

    def _clear_all() -> None:
        cache = get_global_cache()
        for ns in (
            _TEMPLATE_ROTATIONS_CACHE_NS,
            _COMPOSITION_CACHE_NS,
            "db_candidates",
            "valid_template_types",
            "symmetry_templates",
        ):
            cache.clear_namespace(ns)
        geometry_helpers.clear_convex_hull_cache()
        clear_surface_site_cache()
        clear_steric_blmin_cache()
        clear_atomic_radii_cache()

    _clear_all()

    yield

    _clear_all()
