"""Shared names for SCGO / ASE ``ase.db`` layout.

SCGO uses ASE's ``systems`` table; JSON for flags and GA fields lives in a
single column (not a separate ``metadata`` SQLite column on ``systems``).
"""

from __future__ import annotations

# Column on ``systems`` holding JSON (relaxed, raw_score, run_id, etc.)
SYSTEMS_JSON_COLUMN: str = "key_value_pairs"

# Default filesystem glob for locating ASE ``.db`` files under a search root.
DEFAULT_DB_GLOB: str = "**/*.db"

# Private attribute tracking nested SCGO transaction depth on ASE SQLite backends.
_SCGO_TX_DEPTH_ATTR: str = "_scgo_tx_depth"

# Default SQLite connection / streaming / caching parameters for HPC-safe access.
DEFAULT_SQLITE_BUSY_TIMEOUT_MS: int = 30000
DEFAULT_SQLITE_TIMEOUT_S: float = 30.0
DEFAULT_SQLITE_CACHE_SIZE_MB: int = 64
DEFAULT_SQLITE_WAL_AUTOCHECKPOINT: int = 1000
DEFAULT_STREAM_CHUNK_SIZE: int = 100
DEFAULT_UNIFIED_CACHE_MAX_SIZE: int = 4096
DEFAULT_DB_MANAGER_CACHE_TTL_S: int = 300
DEFAULT_DB_STAMP_CACHE_MAX_SIZE: int = 1024
DEFAULT_REGISTRY_MAX_SIZE: int = 16
DEFAULT_FINAL_ID_BATCH_SIZE: int = 500
DEFAULT_RETRY_MAX_RETRIES: int = 3
DEFAULT_RETRY_HPC_MAX_RETRIES: int = 5
DEFAULT_RETRY_INITIAL_DELAY_S: float = 0.1
DEFAULT_RETRY_MAX_DELAY_S: float = 5.0
DEFAULT_RETRY_BACKOFF_FACTOR: float = 2.0
