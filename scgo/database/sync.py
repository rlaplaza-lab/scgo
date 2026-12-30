"""Database retry helpers for transient SQLite and filesystem errors."""

from __future__ import annotations

import errno
import random
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from scgo.database.constants import (
    DEFAULT_RETRY_BACKOFF_FACTOR,
    DEFAULT_RETRY_HPC_MAX_RETRIES,
    DEFAULT_RETRY_INITIAL_DELAY_S,
    DEFAULT_RETRY_MAX_DELAY_S,
    DEFAULT_RETRY_MAX_RETRIES,
)
from scgo.database.transactions import database_transaction
from scgo.exceptions import SCGOValidationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

HPC_DATABASE_EXCEPTIONS = (sqlite3.OperationalError, OSError)

_TRANSIENT_OS_ERRNOS = frozenset(
    code
    for name in ("EAGAIN", "EBUSY", "EIO", "ESTALE", "EINTR", "ETIMEDOUT")
    if (code := getattr(errno, name, None)) is not None
)

_NON_RETRYABLE_OS_ERRORS = (
    FileNotFoundError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
    FileExistsError,
)

_RETRY_RNG = random.SystemRandom()
# Minimum jitter multiplier (half-jitter in [0.5, 1.0]) to decorrelate retries.
_RETRY_JITTER_FLOOR: float = 0.5


def _is_retryable_os_error(error: OSError) -> bool:
    """Return True only for OSErrors carrying a known transient errno."""
    if isinstance(error, _NON_RETRYABLE_OS_ERRORS):
        return False
    return error.errno in _TRANSIENT_OS_ERRNOS


@dataclass(frozen=True)
class RetryConfig:
    """Retry counts and exponential backoff for transient SQLite / I/O errors.

    ``max_retries`` specifies the total number of attempts (clamped to ``>= 1``).
    """

    max_retries: int = DEFAULT_RETRY_MAX_RETRIES
    initial_delay: float = DEFAULT_RETRY_INITIAL_DELAY_S
    max_delay: float = DEFAULT_RETRY_MAX_DELAY_S
    backoff_factor: float = DEFAULT_RETRY_BACKOFF_FACTOR

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_retries", max(1, self.max_retries))
        object.__setattr__(self, "initial_delay", max(0.0, self.initial_delay))
        object.__setattr__(self, "max_delay", max(self.initial_delay, self.max_delay))
        object.__setattr__(self, "backoff_factor", max(1.0, self.backoff_factor))

    def get_delay(self, attempt: int) -> float:
        delay = min(self.initial_delay * (self.backoff_factor**attempt), self.max_delay)
        return delay * _RETRY_RNG.uniform(_RETRY_JITTER_FLOOR, 1.0)


PRESET_DEFAULT = RetryConfig()
PRESET_HPC = RetryConfig(max_retries=DEFAULT_RETRY_HPC_MAX_RETRIES)

_LOG_METHODS = {
    "debug": logger.debug,
    "info": logger.info,
    "warning": logger.warning,
    "error": logger.error,
}


def database_retry(
    operation: Callable[[], Any],
    config: RetryConfig | None = None,
    operation_name: str = "database operation",
    log_level: str = "debug",
    *,
    exception_types: tuple[type[BaseException], ...] | None = None,
) -> Any:
    """Run ``operation`` with exponential backoff on transient errors.

    When ``exception_types`` is ``None`` (default), only
    :exc:`~sqlite3.OperationalError` messages classified by
    ``is_retryable_error`` and transient :exc:`OSError` errors (e.g.
    ``EAGAIN``, ``EBUSY``, ``EIO``, ``ESTALE``, ``EINTR``, ``ETIMEDOUT``) are
    retried; permanent errors such as :exc:`FileNotFoundError` and
    :exc:`PermissionError` fail immediately.

    When ``exception_types`` is set (e.g. ``HPC_DATABASE_EXCEPTIONS``), only
    exceptions matching ``exception_types`` are eligible for retry, while still
    applying ``is_retryable_error`` to :exc:`sqlite3.Error` and rejecting
    permanent filesystem :exc:`OSError` failures immediately.

    Logging (shared by ``retry_transaction``):
    failed attempts and successful recovery use ``log_level`` (default DEBUG);
    final failure is always ERROR.
    """
    effective_config = config or PRESET_DEFAULT
    n_retries = effective_config.max_retries
    if not isinstance(log_level, str) or log_level.lower() not in _LOG_METHODS:
        raise SCGOValidationError(
            f"log_level must be one of {sorted(_LOG_METHODS)}, got {log_level!r}"
        )
    log_func = _LOG_METHODS[log_level.lower()]
    effective_types = (
        exception_types if exception_types is not None else HPC_DATABASE_EXCEPTIONS
    )
    last_error: BaseException | None = None
    attempt = 0

    while True:
        try:
            result = operation()
        except effective_types as e:
            if isinstance(e, sqlite3.Error) and not is_retryable_error(e):
                raise
            if isinstance(e, OSError) and not _is_retryable_os_error(e):
                raise

            last_error = e
            if attempt < n_retries - 1:
                delay = effective_config.get_delay(attempt)
                log_func(
                    "%s: attempt %d/%d failed (%s); retrying in %.2fs",
                    operation_name,
                    attempt + 1,
                    n_retries,
                    e,
                    delay,
                )
                time.sleep(delay)
                attempt += 1
                continue
            logger.error(
                "%s: failed after %d attempts (%s)",
                operation_name,
                n_retries,
                e,
            )
            raise

        if attempt > 0 and last_error is not None:
            log_func(
                "%s: recovered after %d retries (last error: %s)",
                operation_name,
                attempt,
                last_error,
            )
        return result


def is_retryable_error(error: Exception) -> bool:
    """True for SQLite ``OperationalError`` messages that often clear after a wait."""
    if not isinstance(error, sqlite3.OperationalError):
        return False

    msg = str(error).lower()
    if "locked" in msg or "busy" in msg:
        return True

    return any(
        kw in msg
        for kw in (
            "disk i/o error",
            "resource temporarily unavailable",
            "input/output error",
        )
    )


def retry_transaction(
    db_connection,
    operation: Callable[[Any], Any],
    config: RetryConfig | None = None,
    operation_name: str = "transaction",
    isolation_level: str = "IMMEDIATE",
) -> Any:
    """Retry a full database transaction on transient lock errors.

    Runs ``operation(conn)`` inside a fresh
    :func:`~scgo.database.transactions.database_transaction` on each attempt.
    Unlike a yielded context manager, this correctly retries when the body or
    commit raises a retryable :exc:`~sqlite3.OperationalError`. Note that
    ``isolation_level`` applies only to top-level transactions and is advisory
    when ASE already holds an open transaction (nested ``SAVEPOINT``).

    Logging matches :func:`database_retry` (DEBUG attempts / recovery; ERROR on
    final failure).
    """

    def _run_once() -> Any:
        with database_transaction(
            db_connection,
            isolation_level=isolation_level,
        ) as conn:
            return operation(conn)

    return database_retry(
        _run_once,
        config=config or PRESET_HPC,
        operation_name=operation_name,
        log_level="debug",
    )
