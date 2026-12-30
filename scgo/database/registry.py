"""Database registry for fast database lookups.

Simplified in-memory registry for database discovery: lookups never scan the
filesystem, they only stat the registered paths.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from scgo.database.constants import DEFAULT_REGISTRY_MAX_SIZE
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.helpers import get_cluster_formula
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


class DatabaseRegistry:
    """In-memory registry of databases for quick discovery."""

    def __init__(self, base_dir: str | Path):
        """Initialize registry.

        Args:
            base_dir: Base directory (e.g., "output")
        """
        self.base_dir = Path(base_dir).resolve()
        self._lock = threading.Lock()
        self._databases: dict[str, dict[str, Any]] = {}

    def register_database(
        self,
        db_path: Path,
        composition: list[str] | None = None,
        run_id: str | None = None,
    ) -> None:
        """Register a database in the index.

        Databases outside ``base_dir`` cannot be keyed relative to it, so they
        are skipped with a warning instead of being registered.

        Args:
            db_path: Path to database file
            composition: Composition (e.g., ["Pt", "Pt"])
            run_id: Run identifier
        """
        # Build database entry
        db_path_resolved = db_path.resolve()

        try:
            db_key = str(db_path_resolved.relative_to(self.base_dir))
        except ValueError as e:
            logger.warning(
                "Cannot register database: path mismatch between db_path=%s and "
                "base_dir=%s: %s",
                db_path_resolved,
                self.base_dir,
                e,
            )
            return

        entry = {
            "path": db_key,
            "composition_str": (
                self._make_composition_key(composition)
                if composition is not None
                else None
            ),
            "run_id": run_id,
        }

        with self._lock:
            self._databases[db_key] = entry
        logger.debug("Registered database: %s", db_key)

    def find_databases(
        self,
        composition: list[str] | None = None,
        run_id: str | None = None,
    ) -> list[Path]:
        """Find databases matching criteria.

        Args:
            composition: Filter by composition
            run_id: Filter by run ID

        Returns:
            List of matching database paths, skipping entries whose file no
            longer exists on disk
        """
        matches: list[Path] = []
        comp_key = (
            self._make_composition_key(composition) if composition is not None else None
        )

        with self._lock:
            entries = list(self._databases.values())

        for entry in entries:
            if comp_key is not None and entry["composition_str"] != comp_key:
                continue

            if run_id and entry["run_id"] != run_id:
                continue

            db_path = self.base_dir / entry["path"]
            if db_path.is_file():
                matches.append(db_path)

        return matches

    def clear(self) -> None:
        """Clear all registry entries."""
        with self._lock:
            self._databases.clear()
        logger.info("Cleared registry")

    @staticmethod
    def _make_composition_key(composition: list[str]) -> str:
        """Make canonical composition key for indexing."""
        if not composition:
            return ""
        return get_cluster_formula(composition)


# Global registry instance cache
_global_registries: BoundedLRUCache[Path, DatabaseRegistry] = BoundedLRUCache(
    DEFAULT_REGISTRY_MAX_SIZE
)
_global_registries_lock = threading.Lock()


def resolve_registry_root(base_dir: str | Path) -> Path:
    """Resolve the canonical registry root for *base_dir*.

    Uses the nearest enclosing ``*_searches`` directory (including ``base_dir``
    itself) when present; otherwise maps a ``run_*`` trial directory to its
    parent output directory so registration and discovery share one registry.
    """
    base_path = Path(base_dir).resolve()
    if base_path.name.endswith("_searches"):
        return base_path
    search_root = next(
        (p for p in base_path.parents if p.name.endswith("_searches")), None
    )
    if search_root is not None:
        return search_root
    if base_path.name.startswith("run_") and base_path.parent != base_path:
        return base_path.parent
    return base_path


def get_registry(base_dir: str | Path) -> DatabaseRegistry:
    """Get or create a registry for a base directory.

    Args:
        base_dir: Base directory for the registry

    Returns:
        DatabaseRegistry instance (cached)

    Example:
        >>> registry = get_registry("output")
        >>> db_files = registry.find_databases(composition=["Pt", "Pt"])
    """
    base_path = Path(base_dir).resolve()

    with _global_registries_lock:
        existing = _global_registries.get(base_path)
        if existing is not None:
            return existing
        return _global_registries.put(base_path, DatabaseRegistry(base_path))


def clear_registry() -> None:
    """Discard all cached registry instances (useful for tests/sessions)."""
    with _global_registries_lock:
        _global_registries.clear()
