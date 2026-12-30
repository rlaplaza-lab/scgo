"""SCGO Database Module.

Designed for **HPC** use: SQLite on shared filesystems (Lustre, GPFS, NFS-class),
batch jobs, and optional multi-process access. WAL mode is off by default.
Database discovery merges an in-process registry with a ``run_*/`` filesystem
scan so registered and on-disk databases are both found. Prefer job-local
scratch for heavy I/O when your site supports it.
"""

from __future__ import annotations

from scgo.utils.lazy_exports import lazy_submodule_dir, lazy_submodule_getattr

__all__ = [
    "DEFAULT_DB_GLOB",
    "DatabaseSetupError",
    "close_data_connection",
    "get_connection",
    "setup_database",
    "extract_minima_from_database_file",
    "load_previous_run_results",
    "load_reference_structures",
    "load_reference_structures_cached",
    "discover_db_files",
    "list_discovered_db_paths_with_run",
    "database_transaction",
    "HPC_DATABASE_EXCEPTIONS",
    "RetryConfig",
    "database_retry",
    "retry_transaction",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "DEFAULT_DB_GLOB": ("scgo.database.constants", "DEFAULT_DB_GLOB"),
    "DatabaseSetupError": ("scgo.exceptions", "DatabaseSetupError"),
    "close_data_connection": ("scgo.database.connection", "close_data_connection"),
    "get_connection": ("scgo.database.connection", "get_connection"),
    "setup_database": ("scgo.database.helpers", "setup_database"),
    "extract_minima_from_database_file": (
        "scgo.database.helpers",
        "extract_minima_from_database_file",
    ),
    "load_previous_run_results": (
        "scgo.database.helpers",
        "load_previous_run_results",
    ),
    "load_reference_structures": (
        "scgo.database.helpers",
        "load_reference_structures",
    ),
    "load_reference_structures_cached": (
        "scgo.database.helpers",
        "load_reference_structures_cached",
    ),
    "discover_db_files": ("scgo.database.discovery", "discover_db_files"),
    "list_discovered_db_paths_with_run": (
        "scgo.database.discovery",
        "list_discovered_db_paths_with_run",
    ),
    "database_transaction": ("scgo.database.transactions", "database_transaction"),
    "HPC_DATABASE_EXCEPTIONS": ("scgo.database.sync", "HPC_DATABASE_EXCEPTIONS"),
    "RetryConfig": ("scgo.database.sync", "RetryConfig"),
    "database_retry": ("scgo.database.sync", "database_retry"),
    "retry_transaction": ("scgo.database.sync", "retry_transaction"),
}

__getattr__ = lazy_submodule_getattr(globals(), _LAZY_ATTRS, cache=True)
__dir__ = lazy_submodule_dir(__all__)
