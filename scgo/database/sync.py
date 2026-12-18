"""Database retry helpers for transient SQLite and filesystem errors."""

from __future__ import annotations

import errno
import functools
import random
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from scgo.database.transactions import database_transaction
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

HPC_DATABASE_EXCEPTIONS = (sqlite3.OperationalError, OSError)
F = Callable[..., Any]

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

_RETRY_RNG = random.Random()


def _is_retryable_os_error(error: OSError) -> bool:
    """Return True for transient filesystem OSErrors (not permanent path/perm errors)."""
    if isinstance(error, _NON_RETRYABLE_OS_ERRORS):
        return False
    return error.errno is None or error.errno in _TRANSIENT_OS_ERRNOS


@dataclass(frozen=True)
class RetryConfig:
    """Retry counts and exponential backoff for transient SQLite / I/O errors."""

    max_retries: int = 3
    initial_delay: float = 0.1
    max_delay: float = 5.0
    backoff_factor: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_retries", max(1, self.max_retries))
        object.__setattr__(self, "initial_delay", max(0.0, self.initial_delay))
        object.__setattr__(self, "max_delay", max(self.initial_delay, self.max_delay))
        object.__setattr__(self, "backoff_factor", max(1.0, self.backoff_factor))

    def get_delay(self, attempt: int) -> float:
        delay = min(self.initial_delay * (self.backoff_factor**attempt), self.max_delay)
        return delay * _RETRY_RNG.uniform(0.5, 1.0)


PRESET_DEFAULT = RetryConfig(max_retries=3, initial_delay=0.1, backoff_factor=2.0)
PRESET_HPC = RetryConfig(max_retries=5, initial_delay=0.1, backoff_factor=2.0)
PRESET_AGGRESSIVE = PRESET_HPC
PRESET_TS_NETWORK = PRESET_HPC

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

    When ``exception_types`` is set (e.g. ``HPC_DATABASE_EXCEPTIONS``), those
    exception types are retried without the SQLite message filter, while still
    rejecting permanent filesystem :exc:`OSError` failures immediately.

    Logging (shared by ``retry_on_lock`` and ``retry_transaction``):
    failed attempts and successful recovery use ``log_level`` (default DEBUG);
    final failure is always ERROR.
    """
    effective_config = config or PRESET_DEFAULT
    n_retries = effective_config.max_retries
    log_func = _LOG_METHODS.get(log_level.lower(), logger.debug)
    last_error: BaseException | None = None

    for attempt in range(n_retries):
        try:
            result = operation()
        except Exception as e:  # broad by design: only re-raises non-retryable errors
            if exception_types is None:
                if isinstance(e, sqlite3.OperationalError):
                    if not is_retryable_error(e):
                        raise
                elif isinstance(e, OSError):
                    if not _is_retryable_os_error(e):
                        raise
                else:
                    raise
            else:
                if not isinstance(e, exception_types):
                    raise
                if isinstance(e, sqlite3.Error) and not is_retryable_error(e):
                    raise
                if (
                    isinstance(e, OSError)
                    and not isinstance(e, sqlite3.Error)
                    and not _is_retryable_os_error(e)
                ):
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
    raise RuntimeError(f"{operation_name}: exhausted retry budget ({n_retries})")


def is_retryable_error(error: Exception) -> bool:
    """True for SQLite ``OperationalError`` messages that often clear after a wait."""
    if not isinstance(error, sqlite3.OperationalError):
        return False

    msg = str(error).lower()
    if "locked" in msg or "busy" in msg or "readonly" in msg:
        return True

    return any(
        kw in msg
        for kw in (
            "disk i/o error",
            "resource temporarily unavailable",
            "input/output error",
        )
    )


def retry_on_lock(
    config: RetryConfig | None = None,
    operation_name: str = "database operation",
    log_retries: bool = True,
) -> Callable[[F], F]:
    """Decorator to retry callable on transient SQLite / I/O errors.

    Thin wrapper around :func:`database_retry` preserving the decorator API used
    by connection open. Defaults to :data:`PRESET_AGGRESSIVE`. Connection-open
    uses WARNING for retries (``log_retries=True``); other callers typically
    leave the default DEBUG via :func:`database_retry` directly.
    """
    effective_config = config or PRESET_AGGRESSIVE
    log_level = "warning" if log_retries else "debug"

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return database_retry(
                lambda: func(*args, **kwargs),
                config=effective_config,
                operation_name=operation_name,
                log_level=log_level,
            )

        return wrapper  # type: ignore[return-value]

    return decorator


def retry_transaction(
    db_connection,
    operation: Callable[[Any], Any],
    config: RetryConfig | None = None,
    operation_name: str = "transaction",
    isolation_level: str = "DEFERRED",
) -> Any:
    """Retry a full database transaction on transient lock errors.

    Runs ``operation(conn)`` inside a fresh
    :func:`~scgo.database.transactions.database_transaction` on each attempt.
    Unlike a yielded context manager, this correctly retries when the body or
    commit raises a retryable :exc:`~sqlite3.OperationalError`.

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
        config=config or PRESET_AGGRESSIVE,
        operation_name=operation_name,
        log_level="debug",
    )
