"""SCGO exception hierarchy."""

from __future__ import annotations

import sqlite3


class SCGOError(Exception):
    """Base exception for all SCGO errors."""


class SCGOValidationError(SCGOError):
    """Input validation errors.

    Callers that want user-facing ERROR logs should log at the raise site
    (or API/runner boundary); construction alone does not log.
    """


class SCGOConfigurationError(SCGOError):
    """Configuration or system-setup errors."""


class SCGORuntimeError(SCGOError, RuntimeError):
    """Runtime errors during optimization."""


class SCGODatabaseError(SCGOError):
    """Database operation errors."""


class DatabaseSetupError(SCGODatabaseError):
    """Raised when database setup or initialization fails."""


class SCGONotImplementedError(SCGOError):
    """Unimplemented or unavailable functionality."""


class SCGOFileError(SCGOError):
    """File I/O errors."""


# Uniform recoverable per-composition errors isolated by multi-composition campaigns.
CAMPAIGN_RECOVERABLE_ERRORS: tuple[type[Exception], ...] = (
    SCGORuntimeError,
    SCGODatabaseError,
    SCGOFileError,
    SCGOValidationError,
    sqlite3.DatabaseError,
    RuntimeError,
    ValueError,
    OSError,
)
