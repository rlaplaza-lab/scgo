"""Zero-dependency thread-safe LRU caches shared across SCGO."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np

from scgo.constants import DEFAULT_UNIFIED_CACHE_MAX_SIZE
from scgo.utils.validation import validate_int_bounds

__all__ = [
    "BoundedLRUCache",
    "UnifiedCache",
    "atoms_geometry_cache_key",
    "get_global_cache",
]


def atoms_geometry_cache_key(
    atoms: Any,
    *,
    include_species: bool = True,
    include_cell: bool = True,
) -> tuple[Any, ...]:
    """Return a hashable geometry key for ``Atoms`` LRU caches."""
    pos = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    parts: list[Any] = [pos.shape, pos.tobytes()]
    if include_species:
        nums = np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int32)
        parts.append(nums.tobytes())
    if include_cell:
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        pbc = tuple(bool(x) for x in atoms.pbc)
        parts.extend((cell.tobytes(), pbc))
    return tuple(parts)


_K = TypeVar("_K")
_V = TypeVar("_V")
_CACHE_MISSING: Any = object()


class BoundedLRUCache(Generic[_K, _V]):
    """Thread-safe bounded LRU cache backed by ``OrderedDict``."""

    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = validate_int_bounds("maxsize", maxsize, min_val=1)
        self._lock = threading.Lock()
        self._data: OrderedDict[_K, _V] = OrderedDict()

    def get(self, key: _K, default: Any = None) -> Any:
        with self._lock:
            val = self._data.get(key, _CACHE_MISSING)
            if val is _CACHE_MISSING:
                return default
            self._data.move_to_end(key)
            return val

    def put(self, key: _K, value: _V) -> _V:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)
            return value

    def pop(self, key: _K, default: Any = None) -> Any:
        with self._lock:
            return self._data.pop(key, default)

    def delete_matching(self, predicate: Callable[[_K], bool]) -> None:
        with self._lock:
            keys = list(self._data.keys())
        to_delete = [k for k in keys if predicate(k)]
        if not to_delete:
            return
        with self._lock:
            for key in to_delete:
                self._data.pop(key, None)

    def snapshot(self) -> dict[_K, _V]:
        with self._lock:
            return dict(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class UnifiedCache:
    """Thread-safe namespaced LRU cache with single-flight deduplication."""

    def __init__(self, max_size: int = DEFAULT_UNIFIED_CACHE_MAX_SIZE):
        max_size = validate_int_bounds("max_size", max_size, min_val=1)
        self._store: BoundedLRUCache[tuple[str, Any], Any] = BoundedLRUCache(max_size)
        self._inflight_lock = threading.Lock()
        # Maps cache_key -> [done_event, owner_tid, invalidated_by_set].
        self._inflight: dict[tuple[str, Any], list[Any]] = {}
        self._ns_epoch: dict[str, int] = {}

    @property
    def _cache(self) -> dict[tuple[str, Any], Any]:
        return self._store.snapshot()

    def get(self, namespace: str, key: Any, default: Any = None) -> Any:
        return self._store.get((namespace, key), default)

    def set(self, namespace: str, key: Any, value: Any) -> None:
        cache_key = (namespace, key)
        with self._inflight_lock:
            inflight = self._inflight.get(cache_key)
            if inflight is not None:
                inflight[2] = True
            self._store.put(cache_key, value)

    def get_or_compute(
        self, namespace: str, key: Any, compute_func: Callable[[], Any]
    ) -> Any:
        cache_key = (namespace, key)
        tid = threading.get_ident()
        while True:
            with self._inflight_lock:
                val = self._store.get(cache_key, _CACHE_MISSING)
                if val is not _CACHE_MISSING:
                    return val
                inflight_entry = self._inflight.get(cache_key)
                if inflight_entry is None:
                    ev = threading.Event()
                    ns_epoch_at_claim = self._ns_epoch.get(namespace, 0)
                    state: list[Any] = [ev, tid, False]
                    self._inflight[cache_key] = state
                    owner = True
                    inflight_ev: threading.Event | None = None
                else:
                    inflight_ev, owner_tid = inflight_entry[0], inflight_entry[1]
                    if owner_tid == tid:
                        raise RuntimeError(
                            f"Re-entrant UnifiedCache.get_or_compute for key {cache_key!r}"
                        )
                    owner = False
            if not owner:
                if inflight_ev is not None:
                    inflight_ev.wait()
                continue
            try:
                value = compute_func()
                with self._inflight_lock:
                    if (
                        self._ns_epoch.get(namespace, 0) == ns_epoch_at_claim
                        and not state[2]
                    ):
                        self._store.put(cache_key, value)
            finally:
                with self._inflight_lock:
                    cur_entry = self._inflight.get(cache_key)
                    if cur_entry is not None and cur_entry[0] is ev:
                        del self._inflight[cache_key]
                ev.set()
            return value

    def clear_namespace(self, namespace: str) -> None:
        with self._inflight_lock:
            self._ns_epoch[namespace] = self._ns_epoch.get(namespace, 0) + 1
            self._store.delete_matching(lambda k: k[0] == namespace)


_global_cache: UnifiedCache | None = None
_global_cache_lock = threading.Lock()


def get_global_cache(max_size: int = DEFAULT_UNIFIED_CACHE_MAX_SIZE) -> UnifiedCache:
    """Return the global cache singleton (``max_size`` applies on creation only)."""
    global _global_cache
    if _global_cache is None:
        with _global_cache_lock:
            if _global_cache is None:
                _global_cache = UnifiedCache(max_size=max_size)
    return _global_cache
