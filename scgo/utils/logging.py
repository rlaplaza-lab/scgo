"""Root logging setup, verbosity levels, and TRACE support for SCGO."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import threading
from collections.abc import Iterable, Iterator
from typing import Any, TextIO

from scgo.exceptions import SCGOValidationError


def apply_scgo_runtime_warning_filters() -> None:
    """Route Python warnings through logging (do not silence them)."""
    logging.captureWarnings(True)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.propagate = True
    warnings_logger.setLevel(logging.WARNING)


# Define custom TRACE logging level (below DEBUG)
TRACE = 5
logging.addLevelName(TRACE, "TRACE")


def _trace(self, message, *args, **kwargs):
    """Log at TRACE; defers formatting when TRACE is disabled."""
    if self.isEnabledFor(TRACE):
        self._log(TRACE, message, args, **kwargs)


# Install trace method immediately on import (modern logging support)
logging.Logger.trace = _trace  # type: ignore[attr-defined]


# Verbosity level mapping: user-friendly integers to Python logging levels
VERBOSITY_LEVELS: dict[int, int] = {
    0: logging.WARNING,  # quiet - only warnings and errors
    1: logging.INFO,  # normal - key updates + warnings (default)
    2: logging.DEBUG,  # verbose - detailed information
    3: TRACE,  # ultra-verbose - trace-level diagnostics
}

_TORCHINDUCTOR_LOCK_PATH_RE = re.compile(r" on (\S+\.lock)\s*$")


class _InductorFileLockCounter:
    """Count TorchInductor filelock DEBUG records."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events = 0
        self._paths: set[str] = set()

    def record(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "torchinductor" not in message.lower():
            return
        match = _TORCHINDUCTOR_LOCK_PATH_RE.search(message)
        with self._lock:
            self._events += 1
            if match is not None:
                self._paths.add(match.group(1))

    def drain(self) -> tuple[int, int]:
        """Return (event_count, unique_lock_files) and reset."""
        with self._lock:
            count, n_paths = self._events, len(self._paths)
            self._events = 0
            self._paths.clear()
        return count, n_paths


class _FileLockDebugFilter(logging.Filter):
    """Suppress filelock DEBUG spam while letting WARNING/ERROR propagate."""

    def __init__(self, counter: _InductorFileLockCounter) -> None:
        super().__init__()
        self._counter = counter

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno <= logging.DEBUG:
            self._counter.record(record)
            return False
        return True


_filelock_handler: _InductorFileLockCounter | None = None
_filelock_filter: _FileLockDebugFilter | None = None
_OWNED_HANDLER_ATTR = "_scgo_owned_handler"
_active_logging_state: tuple[int, str, bool] | None = None
_active_owned_handler: logging.StreamHandler | None = None
_configure_logging_lock = threading.Lock()


def get_logger(name: str) -> logging.Logger:
    """Return a logger for ``name`` (typically ``__name__``)."""
    return logging.getLogger(name)


DEFAULT_LOG_FORMAT = "%(message)s"
FULL_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_FORMAT_ENV_VAR = "SCGO_LOG_FORMAT"


def resolve_log_format(format_string: str | None = None) -> str:
    """Resolve the console log format.

    Precedence: an explicit ``format_string`` wins; otherwise ``SCGO_LOG_FORMAT``
    selects a named preset (``full`` → ``FULL_LOG_FORMAT``, ``plain`` →
    ``DEFAULT_LOG_FORMAT``) or is used verbatim as a ``%``-style format
    string; otherwise the default ``"%(message)s"`` is used.
    """
    if format_string is not None:
        return format_string
    env = os.environ.get(LOG_FORMAT_ENV_VAR, "").strip()
    if not env:
        return DEFAULT_LOG_FORMAT
    preset = env.lower()
    if preset == "full":
        return FULL_LOG_FORMAT
    if preset in ("plain", "default", "message"):
        return DEFAULT_LOG_FORMAT
    return env


def validate_verbosity(verbosity: object) -> int:
    """Require ``verbosity`` to be an int in ``{0, 1, 2, 3}`` (rejecting bool)."""
    if (
        isinstance(verbosity, bool)
        or not isinstance(verbosity, int)
        or verbosity not in VERBOSITY_LEVELS
    ):
        raise SCGOValidationError(
            f"Invalid verbosity level: {verbosity!r}. Must be 0, 1, 2, or 3."
        )
    return verbosity


def configure_logging(
    verbosity: int = 1,
    format_string: str | None = None,
    hpc_mode: bool | None = None,
) -> None:
    """Configure the root logger for the SCGO package.

    SCGO targets HPC batch jobs: by default third-party loggers are suppressed
    aggressively. Set environment variable ``SCGO_LOCAL_DEV=1`` to use milder
    suppression when ``hpc_mode`` is omitted, or pass ``hpc_mode=False``
    explicitly.

    Args:
        verbosity: Verbosity level (0=quiet, 1=normal, 2=debug, 3=trace).
        format_string: Custom ``%``-style format string. When ``None``, the
            ``SCGO_LOG_FORMAT`` environment variable is consulted
            (``full`` gives ``"%(asctime)s %(levelname)s %(name)s: %(message)s"``,
            ``plain`` gives the default ``"%(message)s"``, and any other value is
            used verbatim). Defaults to ``"%(message)s"``.
        hpc_mode: If True, suppresses more third-party logs (default when None,
            unless ``SCGO_LOCAL_DEV=1``). If False, only WARNING+ for most libs.
    """
    global _active_logging_state, _active_owned_handler
    if hpc_mode is None:
        hpc_mode = os.environ.get("SCGO_LOCAL_DEV") != "1"
    verbosity = validate_verbosity(verbosity)
    resolved_format = resolve_log_format(format_string)
    desired_state = (verbosity, resolved_format, bool(hpc_mode))
    level = VERBOSITY_LEVELS[verbosity]
    root_logger = logging.getLogger()

    with _configure_logging_lock:
        if (
            _active_logging_state == desired_state
            and root_logger.level == level
            and _active_owned_handler is not None
            and _active_owned_handler in root_logger.handlers
            and _active_owned_handler.stream is sys.stdout
            and _active_owned_handler.level == level
            and getattr(_active_owned_handler.formatter, "_fmt", None)
            == resolved_format
        ):
            apply_scgo_runtime_warning_filters()
            _install_filelock_sink(verbosity=verbosity)
            _suppress_third_party_loggers(level, hpc_mode=hpc_mode)
            return

        apply_scgo_runtime_warning_filters()
        root_logger.setLevel(level)

        # Refresh owned console handler only; leave host/pytest handlers alone.
        for handler in root_logger.handlers[:]:
            if getattr(handler, _OWNED_HANDLER_ATTR, False):
                handler.close()
                root_logger.removeHandler(handler)

        console_handler: logging.StreamHandler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        setattr(console_handler, _OWNED_HANDLER_ATTR, True)
        console_handler.setFormatter(logging.Formatter(resolved_format))
        root_logger.addHandler(console_handler)

        _install_filelock_sink(verbosity=verbosity)
        _suppress_third_party_loggers(level, hpc_mode=hpc_mode)
        _active_logging_state = desired_state
        _active_owned_handler = console_handler


def _install_filelock_sink(*, verbosity: int = 1) -> None:
    """Capture filelock DEBUG spam while letting WARNING/ERROR propagate.

    ``filelock`` is a sibling of ``torch``, so torch suppression does not cover
    it. At ``verbosity == 0``, raise ``filelock`` directly to ``WARNING`` to
    skip DEBUG log formatting; otherwise a filter drops ``DEBUG`` records after
    counting TorchInductor compile lock events.
    """
    global _filelock_handler, _filelock_filter
    filelock_logger = logging.getLogger("filelock")
    filelock_logger.propagate = True
    if verbosity == 0:
        filelock_logger.setLevel(logging.WARNING)
        return
    filelock_logger.setLevel(logging.DEBUG)
    if _filelock_handler is None:
        _filelock_handler = _InductorFileLockCounter()
    if _filelock_filter is None:
        _filelock_filter = _FileLockDebugFilter(_filelock_handler)
    if _filelock_filter not in filelock_logger.filters:
        filelock_logger.addFilter(_filelock_filter)


def drain_inductor_filelock_summary(logger: logging.Logger) -> None:
    """Emit one INFO summary if TorchInductor filelock events were captured."""
    if _filelock_handler is None:
        return
    count, n_paths = _filelock_handler.drain()
    if count <= 0:
        return
    logger.info(
        "TorchInductor: %d compile-cache lock event(s) (%d lock file%s)",
        count,
        n_paths,
        "" if n_paths == 1 else "s",
    )


_THIRD_PARTY_LOGGERS: tuple[str, ...] = (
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
)


def _suppress_third_party_loggers(level: int, hpc_mode: bool = False) -> None:
    """Suppress or control third-party library loggers to prevent noise.

    Args:
        level: The logging level to set for third-party loggers.
        hpc_mode: If True, suppresses more aggressively for HPC environments.
    """
    suppression_level = logging.ERROR if hpc_mode else max(level, logging.WARNING)
    for logger_name in _THIRD_PARTY_LOGGERS:
        logging.getLogger(logger_name).setLevel(suppression_level)


def should_show_progress(verbosity: int) -> bool:
    """True when verbosity >= 1 (progress bars enabled for normal+)."""
    return verbosity >= 1


# ---------------------------------------------------------------------------
# Verbosity-gated logging helpers
# ---------------------------------------------------------------------------
# Style contract:
# - After ``configure_logging``, prefer ``logger.info`` / ``logger.debug`` /
#   ``logger.warning`` with %-style formatting (lazy args).
# - Use ``log_*_v`` only when a function takes integer ``verbosity``
#   and needs extra gating beyond the root logger level.
# - v2+ per-item detail is DEBUG (``log_debug_v``),
#   never INFO gated to v2.
# - Phase rollups and banners live in ``scgo.utils.phase_logging``.
# - Prefer %-style: logger.info("Processing %s", item)
# - Avoid f-strings: logger.info(f"Processing {item}")
# - Use logger.exception() for unexpected errors with automatic traceback
# - Use exc_info=(verbosity >= 2) for handled errors with conditional traceback


def _log_v(
    logger: logging.Logger,
    level: str,
    message: str,
    *args: object,
    verbosity: int,
    min_verbosity: int,
) -> None:
    if verbosity >= min_verbosity:
        getattr(logger, level)(message, *args)


def log_debug_v(
    logger: logging.Logger,
    message: str,
    *args: object,
    verbosity: int = 1,
    min_verbosity: int = 2,
) -> None:
    """Log at debug when ``verbosity`` is at least ``min_verbosity`` (default 2)."""
    _log_v(
        logger,
        "debug",
        message,
        *args,
        verbosity=verbosity,
        min_verbosity=min_verbosity,
    )


def log_info_v(
    logger: logging.Logger,
    message: str,
    *args: object,
    verbosity: int = 1,
    min_verbosity: int = 1,
) -> None:
    """Log at info when ``verbosity`` is at least ``min_verbosity`` (default 1)."""
    _log_v(
        logger,
        "info",
        message,
        *args,
        verbosity=verbosity,
        min_verbosity=min_verbosity,
    )


def log_warning_v(
    logger: logging.Logger,
    message: str,
    *args: object,
    verbosity: int = 1,
    min_verbosity: int = 0,
) -> None:
    """Log at warning when ``verbosity`` is at least ``min_verbosity`` (default 0)."""
    _log_v(
        logger,
        "warning",
        message,
        *args,
        verbosity=verbosity,
        min_verbosity=min_verbosity,
    )


class _MatchingStdoutFilter:
    """Line-buffered stdout wrapper that drops lines containing a literal substring."""

    def __init__(
        self,
        underlying: TextIO,
        pattern: str,
        captured: list[str] | None,
    ) -> None:
        self._underlying = underlying
        self._pattern = pattern
        self._captured = captured
        self._buf = ""

    @property
    def encoding(self) -> str:
        return getattr(self._underlying, "encoding", "utf-8")

    def fileno(self) -> int:
        return self._underlying.fileno()

    def isatty(self) -> bool:
        return self._underlying.isatty()

    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        self._buf += data
        written = len(data)
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            full = line + "\n"
            if self._pattern in line:
                if self._captured is not None:
                    self._captured.append(full)
            else:
                self._underlying.write(full)
        return written

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if self._buf:
            if self._pattern in self._buf:
                if self._captured is not None:
                    self._captured.append(self._buf)
            else:
                self._underlying.write(self._buf)
            self._buf = ""
        self._underlying.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._underlying, name)


@contextlib.contextmanager
def suppress_matching_stdout(
    pattern: str,
    *,
    captured: list[str] | None = None,
) -> Iterator[None]:
    """Temporarily drop stdout lines that contain ``pattern``.

    Logging handlers created by ``configure_logging`` already hold a reference
    to the original ``sys.stdout``, so SCGO log records still appear. Optional
    ``captured`` collects suppressed lines for DEBUG re-emission.

    Args:
        pattern: Literal substring matched against each line.
        captured: If provided, append each suppressed line (including newline).
    """
    filter_stream = _MatchingStdoutFilter(sys.stdout, pattern, captured)
    with contextlib.redirect_stdout(filter_stream):
        try:
            yield
        finally:
            filter_stream.flush()
