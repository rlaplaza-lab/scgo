"""Tests for verbosity management, logging configuration, and verbosity forwarding."""

from __future__ import annotations

import io
import logging
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from scgo.algorithms.ga_common import ClusterStartGenerator
from scgo.exceptions import SCGOValidationError
from scgo.runner_api import run_go, run_go_campaign
from scgo.ts_search.parallel_neb import run_parallel_neb_search
from scgo.ts_search.transition_state import find_transition_state
from scgo.utils.logging import (
    TRACE,
    VERBOSITY_LEVELS,
    configure_logging,
    drain_inductor_filelock_summary,
    get_logger,
    log_debug_v,
    log_info_v,
    log_warning_v,
    should_show_progress,
    suppress_matching_stdout,
)
from scgo.utils.runtime_warnings import apply_scgo_runtime_warning_filters
from tests.helpers import capture_logger_records
from tests.ts_search.neb_fixtures import _gas_neb_cfg

CORE_LOGGER_NAME = "scgo.minima_search.core"


@pytest.fixture(autouse=True)
def _restore_logging_and_warnings_state() -> Iterator[None]:
    """Restore global logging and warnings state after every test."""
    root_logger = logging.getLogger()
    orig_root_level = root_logger.level
    orig_root_handlers = list(root_logger.handlers)
    orig_showwarning = warnings.showwarning

    tracked_loggers = ("numpy", "filelock", "py.warnings")
    orig_levels = {name: logging.getLogger(name).level for name in tracked_loggers}
    orig_filters = {
        name: list(logging.getLogger(name).filters) for name in tracked_loggers
    }
    orig_propagate = {
        name: logging.getLogger(name).propagate for name in tracked_loggers
    }

    try:
        yield
    finally:
        root_logger.setLevel(orig_root_level)
        root_logger.handlers[:] = orig_root_handlers
        for name in tracked_loggers:
            lg = logging.getLogger(name)
            lg.setLevel(orig_levels[name])
            lg.filters[:] = orig_filters[name]
            lg.propagate = orig_propagate[name]
        warnings.showwarning = orig_showwarning


@pytest.fixture
def captured_run_trials(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace ``run_trials`` with a stub that records its keyword arguments."""
    captured: dict[str, object] = {}

    def _fake_run_trials(**kwargs: Any) -> list[Any]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr("scgo.runner_go.run_trials", _fake_run_trials)
    monkeypatch.setattr("scgo.runner_go.get_calculator_class", lambda name: EMT)
    return captured


class TestVerbosityLevels:
    """Test verbosity level mapping and configuration."""

    def test_verbosity_levels_mapping(self) -> None:
        """Test that verbosity levels map to correct logging levels."""
        assert VERBOSITY_LEVELS[0] == logging.WARNING
        assert VERBOSITY_LEVELS[1] == logging.INFO
        assert VERBOSITY_LEVELS[2] == logging.DEBUG
        assert VERBOSITY_LEVELS[3] == TRACE

    @pytest.mark.parametrize("verbosity", [0, 1, 2, 3])
    def test_configure_logging_valid_levels(self, verbosity: int) -> None:
        """Test logging configuration with valid verbosity levels."""
        configure_logging(verbosity, hpc_mode=True)
        root_logger = logging.getLogger()
        assert root_logger.level == VERBOSITY_LEVELS[verbosity]

    def test_hpc_mode_default_suppresses_numpy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SCGO_LOCAL_DEV", raising=False)
        configure_logging(1)
        assert logging.getLogger("numpy").level == logging.ERROR

    def test_local_dev_env_relaxes_third_party(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCGO_LOCAL_DEV", "1")
        configure_logging(1)
        assert logging.getLogger("numpy").level == logging.WARNING

    def test_configure_logging_invalid_level(self) -> None:
        """Test that invalid verbosity levels raise SCGOValidationError."""
        with pytest.raises(SCGOValidationError, match="Invalid verbosity level"):
            configure_logging(4)

    def test_configure_logging_preserves_foreign_handlers(self) -> None:
        """configure_logging removes only SCGO-owned handlers."""
        root_logger = logging.getLogger()
        foreign = logging.StreamHandler()
        root_logger.addHandler(foreign)
        try:
            configure_logging(1, hpc_mode=True)
            assert foreign in root_logger.handlers
            owned = [
                h
                for h in root_logger.handlers
                if getattr(h, "_scgo_owned_handler", False)
            ]
            assert len(owned) == 1
            configure_logging(1, hpc_mode=True)  # refreshes owned; keeps foreign
            assert foreign in root_logger.handlers
            owned_after = [
                h
                for h in root_logger.handlers
                if getattr(h, "_scgo_owned_handler", False)
            ]
            assert len(owned_after) == 1
        finally:
            root_logger.removeHandler(foreign)


class TestLoggerFactory:
    """Test logger factory functions."""

    def test_get_logger_returns_logger(self) -> None:
        """Test that get_logger returns a proper logger instance."""
        logger = get_logger("test.module")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test.module"

    def test_get_logger_different_modules(self) -> None:
        """Test that different module names return different loggers."""
        logger1 = get_logger("module1")
        logger2 = get_logger("module2")
        assert logger1 is not logger2
        assert logger1.name == "module1"
        assert logger2.name == "module2"


class TestProgressBarControl:
    """Test progress bar visibility control."""

    def test_should_show_progress(self) -> None:
        """Test progress bar visibility logic."""
        assert not should_show_progress(0)  # quiet
        assert should_show_progress(1)  # normal
        assert should_show_progress(2)  # debug
        assert should_show_progress(3)  # trace


class TestLoggingOutput:
    """Test actual logging output behavior."""

    def test_quiet_mode_output(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that quiet mode (0) only shows warnings and errors."""
        configure_logging(0)
        logger = get_logger("test")

        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")

        captured = capfd.readouterr()
        output = captured.out

        assert "Debug message" not in output
        assert "Info message" not in output
        assert "Warning message" in output
        assert "Error message" in output

    def test_normal_mode_output(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that normal mode (1) shows info, warnings, and errors."""
        configure_logging(1)
        logger = get_logger("test")

        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")

        captured = capfd.readouterr()
        output = captured.out

        assert "Debug message" not in output
        assert "Info message" in output
        assert "Warning message" in output
        assert "Error message" in output

    def test_verbose_mode_output(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that verbose mode (2) shows all messages except trace."""
        configure_logging(2)
        logger: Any = get_logger("test")

        logger.trace("Trace message")
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")

        captured = capfd.readouterr()
        output = captured.out

        assert "Trace message" not in output
        assert "Debug message" in output
        assert "Info message" in output
        assert "Warning message" in output
        assert "Error message" in output

    def test_trace_mode_output(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that trace mode (3) shows all messages including trace."""
        configure_logging(3)
        logger: Any = get_logger("test")

        logger.trace("Trace message")
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")

        captured = capfd.readouterr()
        output = captured.out

        assert "Trace message" in output
        assert "Debug message" in output
        assert "Info message" in output
        assert "Warning message" in output
        assert "Error message" in output

    def test_clean_output_format(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that output format is clean (no timestamps/module names by default)."""
        configure_logging(1)
        logger = get_logger("test")

        logger.info("Test message")

        captured = capfd.readouterr()
        output = captured.out.strip()

        assert output == "Test message"
        assert "test" not in output  # module name should not appear
        assert ":" not in output  # no timestamps or other formatting


class TestVerbosityGatedHelpers:
    """Test verbosity-gated logging helper functions."""

    def test_log_info_v_default(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test log_info_v with default verbosity (1) and min_verbosity (1)."""
        configure_logging(1)
        logger = get_logger("test")
        log_info_v(logger, "Test info message", verbosity=1, min_verbosity=1)
        captured = capfd.readouterr()
        assert "Test info message" in captured.out

    def test_log_info_v_suppressed(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test log_info_v suppressed when verbosity < min_verbosity."""
        configure_logging(0)
        logger = get_logger("test")
        log_info_v(logger, "Should not appear", verbosity=0, min_verbosity=1)
        captured = capfd.readouterr()
        assert "Should not appear" not in captured.out

    def test_log_debug_v_default(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test log_debug_v with verbosity=2, min_verbosity=2."""
        configure_logging(2)
        logger = get_logger("test")
        log_debug_v(logger, "Test debug message", verbosity=2, min_verbosity=2)
        captured = capfd.readouterr()
        assert "Test debug message" in captured.out

    def test_log_debug_v_suppressed_at_verbosity_1(
        self, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Test log_debug_v suppressed when verbosity=1 < min_verbosity=2."""
        configure_logging(1)
        logger = get_logger("test")
        log_debug_v(logger, "Should not appear", verbosity=1, min_verbosity=2)
        captured = capfd.readouterr()
        assert "Should not appear" not in captured.out

    def test_log_warning_v_always_shown_at_0(
        self, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Test log_warning_v shown even at verbosity=0 with min_verbosity=0."""
        configure_logging(0)
        logger = get_logger("test")
        log_warning_v(logger, "Warning message", verbosity=0, min_verbosity=0)
        captured = capfd.readouterr()
        assert "Warning message" in captured.out

    def test_format_string_with_args(self, capfd: pytest.CaptureFixture[str]) -> None:
        """Test that format strings with args work correctly."""
        configure_logging(1)
        logger = get_logger("test")
        log_info_v(
            logger,
            "Processing %d of %d items",
            5,
            10,
            verbosity=1,
            min_verbosity=1,
        )
        captured = capfd.readouterr()
        assert "Processing 5 of 10 items" in captured.out


def test_suppress_matching_stdout(capfd: pytest.CaptureFixture[str]) -> None:
    captured: list[str] = []
    with suppress_matching_stdout("Model Memory Estimation:", captured=captured):
        print("keep me")
        print("Model Memory Estimation: Running forward pass")
        print("also keep")
    out = capfd.readouterr().out
    assert "keep me" in out
    assert "also keep" in out
    assert "Model Memory Estimation" not in out
    assert len(captured) == 1
    assert "Running forward pass" in captured[0]


def test_inductor_filelock_events_suppressed_and_summarized(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """TorchInductor filelock DEBUG spam becomes one INFO summary when drained."""
    configure_logging(2)
    # Drop leftover TorchInductor lock events from earlier tests (xdist workers).
    drain_inductor_filelock_summary(get_logger("test.inductor_filelock.preclear"))
    capfd.readouterr()

    filelock_logger = logging.getLogger("filelock")
    lock_path = "/tmp/torchinductor_test/locks/abc.lock"
    for msg in (
        "Attempting to acquire lock 123 on %s",
        "Lock 123 acquired on %s",
        "Attempting to release lock 123 on %s",
        "Lock 123 released on %s",
    ):
        filelock_logger.debug(msg, lock_path)
    filelock_logger.debug("Attempting to acquire lock 9 on /tmp/other.lock")

    out = capfd.readouterr().out
    assert "Attempting to acquire lock" not in out
    assert "torchinductor" not in out

    scgo_logger = get_logger("test.inductor_filelock")
    drain_inductor_filelock_summary(scgo_logger)
    out = capfd.readouterr().out
    assert out.count("TorchInductor:") == 1
    assert "4 compile-cache lock event(s)" in out
    assert "1 lock file" in out

    drain_inductor_filelock_summary(scgo_logger)
    assert "TorchInductor:" not in capfd.readouterr().out


class TestIntegration:
    """Integration tests for verbosity system."""

    def test_multiple_loggers_same_verbosity(
        self, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Test that multiple loggers respect the same verbosity setting."""
        configure_logging(1)
        logger1 = get_logger("module1")
        logger2 = get_logger("module2")

        logger1.info("Message from module1")
        logger2.info("Message from module2")

        captured = capfd.readouterr()
        output = captured.out

        assert "Message from module1" in output
        assert "Message from module2" in output

    def test_verbosity_change_affects_all_loggers(
        self, capfd: pytest.CaptureFixture[str]
    ) -> None:
        """Test that changing verbosity affects all existing loggers."""
        configure_logging(0)  # quiet
        logger = get_logger("test")

        logger.info("Should not appear")
        captured1 = capfd.readouterr()
        assert "Should not appear" not in captured1.out

        configure_logging(1)  # normal

        logger.info("Should appear now")
        captured2 = capfd.readouterr()
        assert "Should appear now" in captured2.out


def test_trace_always_available() -> None:
    """Trace method is always available on import."""
    assert hasattr(logging.Logger, "trace")


def test_runtime_warning_filters_reapply_after_capture_reset(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """apply_scgo_runtime_warning_filters must re-install after captureWarnings(False)."""
    apply_scgo_runtime_warning_filters()
    logging.captureWarnings(False)
    apply_scgo_runtime_warning_filters()

    with caplog.at_level(logging.WARNING, logger="py.warnings"):
        warnings.warn("reapplied warning test", UserWarning, stacklevel=1)
    assert "reapplied warning test" in caplog.text


def test_matching_stdout_filter_delegates_fileno(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_MatchingStdoutFilter.fileno() delegates to the underlying stream (not StringIO)."""

    class _FakeStream(io.StringIO):
        def fileno(self) -> int:
            return 42

    fake_stdout = _FakeStream()
    monkeypatch.setattr(sys, "stdout", fake_stdout)

    with suppress_matching_stdout("DROP_ME"):
        assert sys.stdout.fileno() == 42
        assert sys.stdout.writable() is True
        print("KEEP_ME")
        print("DROP_ME now")

    assert fake_stdout.getvalue() == "KEEP_ME\n"


# ---------------------------------------------------------------------------
# Run-level verbosity forwarding across GO, batch initialization, and NEB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verbosity", [0, 1, 2])
def test_run_go_forwards_verbosity_to_run_trials(
    captured_run_trials: dict[str, object], tmp_path: Path, verbosity: int
) -> None:
    run_go(
        ["Pt", "Pt"],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=verbosity,
        output_dir=tmp_path,
    )

    assert captured_run_trials["verbosity"] == verbosity


def test_run_go_campaign_forwards_verbosity_to_run_trials(
    captured_run_trials: dict[str, object], tmp_path: Path
) -> None:
    run_go_campaign(
        [["Pt", "Pt"]],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
    )

    assert captured_run_trials["verbosity"] == 0


@pytest.mark.parametrize(
    "verbosity,expect_info",
    [(0, False), (1, True)],
)
def test_run_go_verbosity_gates_run_trials_info_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    verbosity: int,
    expect_info: bool,
) -> None:
    """``verbosity=0`` must silence INFO logging emitted from ``run_trials``."""
    captured_records: list[logging.LogRecord] = []
    core_logger = logging.getLogger(CORE_LOGGER_NAME)

    def _fake_run_trials(**kwargs: Any) -> list[Any]:
        # ``configure_logging`` already ran inside the runner; re-enable INFO on
        # the root logger so this assertion isolates the verbosity gate itself
        # instead of the global log level.
        root = logging.getLogger()
        previous_level = root.level
        root.setLevel(logging.INFO)
        try:
            with capture_logger_records(CORE_LOGGER_NAME) as records:
                log_info_v(
                    core_logger,
                    "run_trials info message",
                    verbosity=int(kwargs.get("verbosity", 1)),
                )
                captured_records.extend(records)
        finally:
            root.setLevel(previous_level)
        return []

    monkeypatch.setattr("scgo.runner_go.run_trials", _fake_run_trials)
    monkeypatch.setattr("scgo.runner_go.get_calculator_class", lambda name: EMT)

    run_go(
        ["Pt", "Pt"],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=verbosity,
        output_dir=tmp_path,
    )

    info_messages = [
        record.getMessage()
        for record in captured_records
        if record.levelno >= logging.INFO
    ]
    assert bool(info_messages) is expect_info


@pytest.mark.parametrize("verbosity", [0, 2])
def test_cluster_start_generator_forwards_verbosity_to_batch(
    monkeypatch: pytest.MonkeyPatch, verbosity: int
) -> None:
    """Gas ClusterStartGenerator must pass run verbosity into batch init."""
    captured: dict[str, object] = {}

    def _fake_batch(**kwargs: Any) -> list[Atoms]:
        captured.update(kwargs)
        n = int(kwargs["n_structures"])
        return [Atoms("Pt2") for _ in range(n)]

    monkeypatch.setattr(
        "scgo.algorithms.ga_common.create_initial_cluster_batch", _fake_batch
    )

    ClusterStartGenerator(
        composition=["Pt", "Pt"],
        vacuum=8.0,
        rng=np.random.default_rng(0),
        population_size=3,
        verbosity=verbosity,
    )

    assert captured["verbosity"] == verbosity


@pytest.mark.parametrize("verbosity", [0, 2])
def test_find_transition_state_forwards_verbosity_to_interpolate_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verbosity: int
) -> None:
    """Serial NEB must thread run verbosity into interpolate_path."""
    captured: dict[str, object] = {}
    reactant = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    product = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    reactant.calc = EMT()
    product.calc = EMT()

    def _fake_interpolate(*args: Any, **kwargs: Any) -> list[Atoms]:
        captured.update(kwargs)
        raise RuntimeError("stop after interpolate_path")

    monkeypatch.setattr(
        "scgo.ts_search.transition_state.interpolate_path", _fake_interpolate
    )

    result = find_transition_state(
        reactant,
        product,
        EMT(),
        output_dir=str(tmp_path),
        pair_id="0_1",
        verbosity=verbosity,
        neb_steps=1,
        n_images=3,
        align_endpoints=False,
    )

    assert captured["verbosity"] == verbosity
    assert result["error"] == "stop after interpolate_path"


@pytest.mark.parametrize("verbosity", [0, 2])
def test_parallel_neb_forwards_verbosity_to_interpolate_and_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verbosity: int
) -> None:
    """Parallel NEB must thread run verbosity into interpolate_path and save."""
    interpolate_captured: dict[str, object] = {}
    save_captured: dict[str, object] = {}

    a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    minima = [(0.0, a), (1.0, b)]
    pairs = [(0, 1)]

    def _fake_prepare(
        reactant: Atoms, product: Atoms, neb_cfg: Any
    ) -> tuple[Atoms, Atoms]:
        return reactant.copy(), product.copy()

    def _fake_interpolate(*args: Any, **kwargs: Any) -> list[Atoms]:
        interpolate_captured.update(kwargs)
        n_images = int(kwargs.get("n_images", 3))
        return [a.copy() for _ in range(n_images + 2)]

    def _fake_save(*args: Any, **kwargs: Any) -> None:
        save_captured.update(kwargs)

    def _fake_validate(*args: Any, **kwargs: Any) -> None:
        raise SCGOValidationError("reject path after interpolate")

    monkeypatch.setattr(
        "scgo.ts_search.parallel_neb.prepare_neb_endpoints", _fake_prepare
    )
    monkeypatch.setattr(
        "scgo.ts_search.parallel_neb.interpolate_path", _fake_interpolate
    )
    monkeypatch.setattr("scgo.ts_search.parallel_neb.save_neb_result", _fake_save)
    monkeypatch.setattr(
        "scgo.ts_search.parallel_neb.validate_initial_neb_path", _fake_validate
    )

    results, _meta = run_parallel_neb_search(
        pairs,
        minima,
        neb_cfg=_gas_neb_cfg(neb_steps=1),
        run_dir=Path(tmp_path),
        rng=None,
        relaxer=MagicMock(),
        verbosity=verbosity,
    )

    assert interpolate_captured["verbosity"] == verbosity
    assert save_captured["verbosity"] == verbosity
    assert len(results) == 1
    assert results[0]["status"] == "skipped"
