"""Unified database manager for SCGO.

Provides a high-level interface for all database operations with built-in
caching and consistent error handling.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from ase import Atoms

from scgo.constants import DEFAULT_DIVERSITY_MAX_REFERENCES
from scgo.database.connection import SqliteFileFingerprint, stat_sqlite_fingerprint
from scgo.database.constants import DEFAULT_DB_MANAGER_CACHE_TTL_S
from scgo.database.discovery import (
    _filter_by_composition,
    _filter_scgo_databases,
    annotate_db_paths_with_run,
    discover_db_files,
)
from scgo.database.helpers import (
    load_previous_run_results,
    load_reference_structures,
)
from scgo.metadata.run_dir import resolve_run_id_from_db_path
from scgo.utils.cache import get_global_cache
from scgo.utils.helpers import copy_atoms, get_cluster_formula
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_FilesFingerprint = tuple[SqliteFileFingerprint, ...]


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
        cache_ttl_seconds: int = DEFAULT_DB_MANAGER_CACHE_TTL_S,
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
        entries: list[SqliteFileFingerprint] = []
        for path in paths:
            fp = stat_sqlite_fingerprint(path)
            if fp is None:
                logger.debug("Skipping unreadable path in fingerprint: %s", path)
                continue
            entries.append(fp)
        return tuple(sorted(entries))

    def _resolve_discovered_entries(
        self,
        candidate_paths: list[Path],
        composition: list[str],
        *,
        run_id_by_path: dict[Path, str | None] | None = None,
    ) -> list[tuple[str, str | None]]:
        """Filter already-discovered DB paths to SCGO + matching composition with run IDs."""
        scgo_paths = _filter_scgo_databases(candidate_paths)
        matching_paths = _filter_by_composition(self.base_dir, scgo_paths, composition)
        if run_id_by_path is not None:
            return [(str(p), run_id_by_path[p]) for p in matching_paths]
        return annotate_db_paths_with_run(self.base_dir, matching_paths)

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

        age = time.monotonic() - timestamp
        if age >= self.cache_ttl_seconds:
            return False, None
        return True, value

    def _store_cached(
        self, cache_key: str, value: Any, fingerprint: _FilesFingerprint
    ) -> None:
        """Store ``value`` alongside its ``fingerprint`` and a fresh timestamp."""
        self._cache.set(
            self._cache_namespace, cache_key, (value, fingerprint, time.monotonic())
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
            formula,
            current_run_id,
            db_filename,
            prefer_final_unique,
        )
        # Cheap file discovery (stat + glob only, no SQLite opens) to validate cache.
        # Exclude current_run_id BEFORE fingerprinting/probing so active writes to
        # the current run's DB never bust the cache or open SQLite needlessly.
        raw_candidates = discover_db_files(
            self.base_dir,
            db_filename=db_filename if db_filename else "*.db",
            merge_registry=True,
            require_scgo=False,
            nested_under_run=True,
        )
        base_s = str(self.base_dir)
        run_id_by_path: dict[Path, str | None] = {}
        candidate_paths: list[Path] = []
        for p in raw_candidates:
            rid = resolve_run_id_from_db_path(str(p), base_dir=base_s)
            if current_run_id and rid == current_run_id:
                continue
            run_id_by_path[p] = rid
            candidate_paths.append(p)

        fp: _FilesFingerprint | None = None
        if self.enable_caching:
            fp = self._compute_files_fingerprint(candidate_paths)
            if not force_reload:
                hit, cached = self._get_valid_cached(cache_key, fp)
                if hit:
                    logger.debug("Using cached previous results for %s", formula)
                    return [(float(e), copy_atoms(a)) for e, a in cached]

        logger.info("Attempting to load previous results for %s", formula)

        discovered = self._resolve_discovered_entries(
            candidate_paths, composition, run_id_by_path=run_id_by_path
        )
        minima = load_previous_run_results(
            base_output_dir=str(self.base_dir),
            db_filename=db_filename,
            composition=composition,
            current_run_id=current_run_id,
            prefer_final_unique=prefer_final_unique,
            discovered_entries=discovered,
        )

        logger.debug("Loaded %s minima from previous runs", len(minima))
        if self.enable_caching and fp is not None:
            self._store_cached(cache_key, minima, fp)
            return [(float(e), copy_atoms(a)) for e, a in minima]
        return minima

    def load_reference_structures(
        self,
        db_glob_pattern: str,
        composition: list[str] | None = None,
        max_structures: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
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
            get_cluster_formula(composition) if composition else None,
            max_structures,
        )
        matched_paths = discover_db_files(
            self.base_dir,
            pattern=db_glob_pattern,
            merge_registry=False,
            require_scgo=False,
        )
        fp: _FilesFingerprint | None = None
        if self.enable_caching:
            fp = self._compute_files_fingerprint(matched_paths)
            if not force_reload:
                hit, cached = self._get_valid_cached(cache_key, fp)
                if hit:
                    if composition:
                        formula = get_cluster_formula(composition)
                        logger.debug(
                            "Using cached reference structures for %s", formula
                        )
                    else:
                        logger.debug("Using cached reference structures")
                    return [copy_atoms(a) for a in cached]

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

        logger.debug("Loaded %s reference structures", len(structures))
        if self.enable_caching and fp is not None:
            self._store_cached(cache_key, structures, fp)
            return [copy_atoms(a) for a in structures]
        return structures

    def close(self) -> None:
        """Close the manager without evicting shared cache entries."""

    def __enter__(self) -> SCGODatabaseManager:
        return self

    def __exit__(self, *args: Any) -> Literal[False]:
        self.close()
        return False
