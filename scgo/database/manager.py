"""Unified database manager for SCGO.

Provides a high-level interface for all database operations with built-in
caching and consistent error handling.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from ase import Atoms

from scgo.database.cache import get_global_cache
from scgo.database.discovery import discover_db_files, list_discovered_db_paths_with_run
from scgo.database.helpers import (
    load_previous_run_results,
    load_reference_structures,
)
from scgo.utils.helpers import get_cluster_formula
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_FileFingerprintEntry = tuple[
    str, int, int, tuple[int, int] | None, tuple[int, int] | None
]
_FilesFingerprint = tuple[_FileFingerprintEntry, ...]


class SCGODatabaseManager:
    """Lightweight database manager for SCGO operations.

    Provides a high-level cached interface for loading previous run results
    and reference structures for diversity calculations.

    Example::

        >>> with SCGODatabaseManager(base_dir="output") as manager:
        ...     refs = manager.load_reference_structures(DEFAULT_DB_GLOB)
    """

    def __init__(
        self,
        base_dir: str | Path,
        enable_caching: bool = True,
        cache_ttl_seconds: int = 300,
    ):
        """Initialize database manager.

        Args:
            base_dir: Base directory for database operations
            enable_caching: Whether to cache loaded results (default True)
            cache_ttl_seconds: Cache time-to-live in seconds (default 300)
        """
        self.base_dir = Path(base_dir)
        self.enable_caching = enable_caching
        self.cache_ttl_seconds = cache_ttl_seconds

        # Initialize unified cache
        self._cache = get_global_cache()
        self._cache_namespace = "db_manager"
        self._cache_key_prefix = f"{self.base_dir.resolve()}:"

        logger.debug(
            "Initialized SCGODatabaseManager: base_dir=%s, caching=%s",
            base_dir,
            "enabled" if enable_caching else "disabled",
        )

    def _make_cache_key(self, kind: str, *parts: Any) -> str:
        """Build a base_dir-scoped string cache key for ``clear_prefix``."""
        return f"{self._cache_key_prefix}{kind}:{parts!r}"

    def _compute_files_fingerprint(self, paths: list[Path]) -> _FilesFingerprint:
        entries: list[_FileFingerprintEntry] = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                logger.debug("Skipping unreadable path in fingerprint: %s", path)
                continue
            wal_path = Path(f"{path}-wal")
            wal_info: tuple[int, int] | None = None
            try:
                wal_stat = wal_path.stat()
                wal_info = (int(wal_stat.st_mtime_ns), int(wal_stat.st_size))
            except OSError:
                wal_info = None
            journal_path = Path(f"{path}-journal")
            journal_info: tuple[int, int] | None = None
            try:
                journal_stat = journal_path.stat()
                journal_info = (
                    int(journal_stat.st_mtime_ns),
                    int(journal_stat.st_size),
                )
            except OSError:
                journal_info = None
            entries.append(
                (
                    str(path.resolve()),
                    int(stat.st_mtime_ns),
                    int(stat.st_size),
                    wal_info,
                    journal_info,
                )
            )
        return tuple(sorted(entries))

    def _get_valid_cached(
        self, cache_key: str, fingerprint: _FilesFingerprint
    ) -> tuple[bool, Any]:
        """Atomically fetch and validate a cached entry.

        Returns ``(True, value)`` when caching is enabled, the entry is present,
        the recorded file fingerprint matches *fingerprint*, and the entry age
        is strictly less than ``cache_ttl_seconds``. Otherwise returns
        ``(False, None)``.
        """
        if not self.enable_caching:
            return False, None

        entry = self._cache.get(self._cache_namespace, cache_key)
        if entry is None:
            return False, None
        value, fp_stored, timestamp = entry
        if fp_stored != fingerprint:
            return False, None

        age = time.time() - timestamp
        if age >= self.cache_ttl_seconds:
            return False, None
        return True, value

    def _store_cached(
        self, cache_key: str, value: Any, fingerprint: _FilesFingerprint
    ) -> None:
        """Store ``value`` alongside its ``fingerprint`` and a fresh timestamp."""
        self._cache.set(
            self._cache_namespace, cache_key, (value, fingerprint, time.time())
        )

    def clear_cache(self) -> None:
        """Clear cached results scoped to this manager's ``base_dir``."""
        self._cache.clear_prefix(self._cache_namespace, self._cache_key_prefix)
        logger.debug("Cleared database manager cache for %s", self.base_dir)

    def load_previous_results(
        self,
        composition: list[str],
        current_run_id: str | None = None,
        db_filename: str | None = None,
        force_reload: bool = False,
        prefer_final_unique: bool = True,
    ) -> list[tuple[float, Atoms]]:
        """Load all minima from previous runs for this composition.

        Results are cached for improved performance on repeated calls.

        Args:
            composition: List of atomic symbols to filter by
            current_run_id: Current run ID to exclude from loading
            db_filename: Specific database filename to look for (optional)
            force_reload: Force reload from disk, bypassing cache
            prefer_final_unique: If True (default), only ``final_unique_minimum``
                rows are loaded. Set False to include all relaxed structures.
                Transition states are excluded either way.

        Returns:
            List of (energy, Atoms) tuples from all previous runs
        """
        formula = get_cluster_formula(composition)
        cache_key = self._make_cache_key(
            "prev_results",
            tuple(composition),
            current_run_id,
            db_filename,
            prefer_final_unique,
        )
        # Cheap file discovery (stat + glob only, no SQLite opens) to validate cache.
        candidate_paths = discover_db_files(
            self.base_dir,
            db_filename=db_filename if db_filename else "*.db",
            merge_registry=True,
            require_scgo=False,
            nested_under_run=True,
        )
        fp = self._compute_files_fingerprint(candidate_paths)

        if not force_reload:
            hit, cached = self._get_valid_cached(cache_key, fp)
            if hit:
                logger.debug("Using cached previous results for %s", formula)
                return cached

        logger.info("Attempting to load previous results for %s", formula)

        discovered = list_discovered_db_paths_with_run(
            self.base_dir,
            composition=composition,
            db_filename=db_filename,
        )
        minima = load_previous_run_results(
            base_output_dir=str(self.base_dir),
            db_filename=db_filename,
            composition=composition,
            current_run_id=current_run_id,
            prefer_final_unique=prefer_final_unique,
            discovered_entries=discovered,
        )

        if self.enable_caching:
            self._store_cached(cache_key, minima, fp)

        logger.debug("Loaded %s minima from previous runs", len(minima))
        return minima

    def load_reference_structures(
        self,
        db_glob_pattern: str,
        composition: list[str] | None = None,
        max_structures: int = 100,
        force_reload: bool = False,
    ) -> list[Atoms]:
        """Load reference structures for diversity calculation.

        Results are cached for improved performance.

        Args:
            db_glob_pattern: Glob pattern to find database files, resolved
                relative to ``base_dir``
            composition: Optional composition filter
            max_structures: Maximum number of structures to load
            force_reload: Force reload from disk, bypassing cache

        Returns:
            List of Atoms objects sorted by energy (lowest first)
        """
        cache_key = self._make_cache_key(
            "ref_structs",
            db_glob_pattern,
            tuple(composition) if composition else None,
            max_structures,
        )
        matched_paths = discover_db_files(
            self.base_dir,
            pattern=db_glob_pattern,
            merge_registry=False,
            require_scgo=False,
        )
        fp = self._compute_files_fingerprint(matched_paths)

        if not force_reload:
            hit, cached = self._get_valid_cached(cache_key, fp)
            if hit:
                if composition:
                    formula = get_cluster_formula(composition)
                    logger.debug("Using cached reference structures for %s", formula)
                else:
                    logger.debug("Using cached reference structures")
                return cached

        if composition:
            formula = get_cluster_formula(composition)
            logger.debug("Loading reference structures for %s", formula)
        else:
            logger.debug("Loading reference structures (all compositions)")

        structures = load_reference_structures(
            db_glob_pattern=str(self.base_dir / db_glob_pattern),
            composition=composition,
            max_structures=max_structures,
            base_dir=self.base_dir,
            db_files=matched_paths,
        )

        if self.enable_caching:
            self._store_cached(cache_key, structures, fp)

        logger.debug("Loaded %s reference structures", len(structures))
        return structures

    def close(self) -> None:
        """Close the manager without evicting shared cache entries."""

    def __enter__(self) -> SCGODatabaseManager:
        return self

    def __exit__(self, *args: Any) -> Literal[False]:
        self.close()
        return False
