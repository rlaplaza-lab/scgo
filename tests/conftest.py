"""Shared pytest fixtures for the SCGO test suite."""

import contextlib
import importlib
import logging
import os
import warnings
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pytest
from ase.calculators.emt import EMT

from scgo.surface.config import SurfaceSystemConfig
from scgo.utils.logging import _THIRD_PARTY_LOGGERS
from scgo.utils.parallel_workers import _available_cpu_count
from tests.constants import (
    PT2_DIMER_POSITIONS,
    PT3_TRIANGLE_POSITIONS,
    TEST_VACUUM_GAS,
    TEST_VACUUM_SLAB,
)
from tests.helpers import (
    build_pt111_slab,
    create_test_atoms,
    gas_fixture_atoms,
)

_TORCHSIM_TEST_FILES: tuple[str, ...] = (
    "test_torchsim_calculator_regressions.py",
    "test_torchsim_fixatoms_mapping.py",
    "test_torchsim_point_group.py",
    "test_ts_all_system_types.py",
)


def _require_or_skip_module(mod_name: str) -> None:
    if os.environ.get("SCGO_CI_NO_MLIP_SKIPS") == "1":
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            pytest.fail(
                f"Required MLIP dependency {mod_name!r} failed to import under "
                f"SCGO_CI_NO_MLIP_SKIPS=1: {exc}"
            )
    else:
        pytest.importorskip(mod_name)


def _torchsim_available() -> bool:
    try:
        importlib.import_module("torch_sim")
        return True
    except ImportError:
        return False


def pytest_report_header(config: pytest.Config) -> str | None:  # noqa: ARG001
    if not _torchsim_available():
        return (
            "WARNING: torch_sim is not installed; 4 TorchSim test modules "
            f"({', '.join(_TORCHSIM_TEST_FILES)}) will collect 0 tests."
        )
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if os.environ.get("SCGO_CI_REQUIRE_TORCHSIM") != "1":
        return
    if not _torchsim_available():
        raise pytest.UsageError(
            "SCGO_CI_REQUIRE_TORCHSIM=1: torch_sim is not installed; "
            f"{list(_TORCHSIM_TEST_FILES)} collected 0 tests."
        )
    if any(str(a).rstrip("/") == "tests" for a in config.args):
        collected = {item.path.name for item in items}
        missing = [f for f in _TORCHSIM_TEST_FILES if f not in collected]
        if missing:
            raise pytest.UsageError(
                f"SCGO_CI_REQUIRE_TORCHSIM=1: expected tests from {missing}, got 0."
            )


def pytest_runtest_setup(item):
    if item.get_closest_marker("requires_cuda"):
        try:
            import torch
        except ImportError:
            if os.environ.get("SCGO_CI_NO_MLIP_SKIPS") == "1":
                pytest.fail("PyTorch not installed under SCGO_CI_NO_MLIP_SKIPS=1")
            pytest.skip("PyTorch not installed")

        if not torch.cuda.is_available():
            if os.environ.get("SCGO_CI_NO_MLIP_SKIPS") == "1":
                pytest.fail("CUDA not available under SCGO_CI_NO_MLIP_SKIPS=1")
            pytest.skip("CUDA not available")
    if item.get_closest_marker("requires_multicore") and _available_cpu_count() < 2:
        pytest.skip("Requires >=2 CPUs")
    if item.get_closest_marker("requires_mace"):
        _require_or_skip_module("mace")
        _require_or_skip_module("torch_sim")
    if item.get_closest_marker("requires_upet"):
        _require_or_skip_module("upet")
        _require_or_skip_module("metatomic_torchsim")
        _require_or_skip_module("torch_sim")
    if item.get_closest_marker("requires_uma"):
        _require_or_skip_module("fairchem.core")
        _require_or_skip_module("torch_sim")


_TRACKED_LOGGERS: tuple[str, ...] = (*_THIRD_PARTY_LOGGERS, "filelock", "py.warnings")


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

    import scgo.utils.logging as scgo_logging

    orig_active_state = scgo_logging._active_logging_state
    orig_owned_handler = scgo_logging._active_owned_handler
    orig_filelock_handler = scgo_logging._filelock_handler
    orig_filelock_filter = scgo_logging._filelock_filter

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
        scgo_logging._active_logging_state = orig_active_state
        scgo_logging._active_owned_handler = orig_owned_handler
        scgo_logging._filelock_handler = orig_filelock_handler
        scgo_logging._filelock_filter = orig_filelock_filter
        if orig_filelock_handler is not None:
            orig_filelock_handler.drain()
        warnings.showwarning = orig_showwarning
        cast(list[Any], warnings.filters)[:] = orig_filters


@pytest.fixture
def no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable sleep backoff in ``scgo.database.sync.database_retry``."""
    monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)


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
    from scgo.database.registry import clear_registry
    from scgo.initialization import geometry_helpers
    from scgo.initialization.atomic_radii import clear_atomic_radii_cache
    from scgo.initialization.initialization_config import _COMPOSITION_CACHE_NS
    from scgo.metadata.db_stamp import clear_db_stamp_cache
    from scgo.surface import clear_surface_caches
    from scgo.utils.cache import get_global_cache

    def _clear_all() -> None:
        cache = get_global_cache()
        for ns in (
            _COMPOSITION_CACHE_NS,
            "db_candidates",
            "db_ref_structs",
            "valid_template_types",
            "symmetry_templates",
        ):
            cache.clear_namespace(ns)
        geometry_helpers.clear_convex_hull_cache()
        clear_surface_site_cache()
        clear_surface_caches()
        clear_atomic_radii_cache()
        clear_db_stamp_cache()
        clear_registry()

    _clear_all()

    yield

    _clear_all()
