"""Zero-dependency thread-safe LRU caches shared across SCGO."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeVar

import numpy as np

from scgo.constants import DEFAULT_UNIFIED_CACHE_MAX_SIZE
from scgo.exceptions import SCGOValidationError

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
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._data: OrderedDict[_K, _V] = OrderedDict()

    def _get_unlocked(self, key: _K, default: Any = None) -> Any:
        val = self._data.get(key, _CACHE_MISSING)
        if val is _CACHE_MISSING:
            return default
        self._data.move_to_end(key)
        return val

    def _put_unlocked(self, key: _K, value: _V) -> _V:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)
        return value

    def get(self, key: _K, default: Any = None) -> Any:
        with self._lock:
            return self._get_unlocked(key, default)

    def put(self, key: _K, value: _V) -> _V:
        with self._lock:
            return self._put_unlocked(key, value)

    def pop(self, key: _K, default: Any = None) -> Any:
        with self._lock:
            return self._data.pop(key, default)

    def keys(self) -> list[_K]:
        with self._lock:
            return list(self._data.keys())

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class UnifiedCache:
    """Thread-safe namespaced LRU cache with single-flight deduplication."""

    def __init__(self, max_size: int = DEFAULT_UNIFIED_CACHE_MAX_SIZE):
        if max_size <= 0:
            raise SCGOValidationError("max_size must be a positive integer")
        self._store: BoundedLRUCache[tuple[str, Any], Any] = BoundedLRUCache(max_size)
        self._lock = self._store._lock
        self._cache = self._store._data
        self._inflight: dict[tuple[str, Any], threading.Event] = {}

    def get(self, namespace: str, key: Any, default: Any = None) -> Any:
        return self._store.get((namespace, key), default)

    def set(self, namespace: str, key: Any, value: Any) -> None:
        self._store.put((namespace, key), value)

    def get_or_compute(
        self, namespace: str, key: Any, compute_func: Callable[[], Any]
    ) -> Any:
        cache_key = (namespace, key)
        while True:
            with self._lock:
                val = self._store._get_unlocked(cache_key, _CACHE_MISSING)
                if val is not _CACHE_MISSING:
                    return val
                inflight_ev = self._inflight.get(cache_key)
                if inflight_ev is None:
                    ev = threading.Event()
                    self._inflight[cache_key] = ev
                    owner = True
                else:
                    owner = False
            if not owner:
                if inflight_ev is not None:
                    inflight_ev.wait()
                continue
            try:
                value = compute_func()
                with self._lock:
                    self._store._put_unlocked(cache_key, value)
            finally:
                with self._lock:
                    if self._inflight.get(cache_key) is ev:
                        del self._inflight[cache_key]
                ev.set()
            return value

    def clear_namespace(self, namespace: str) -> None:
        with self._lock:
            for key in [k for k in self._cache if k[0] == namespace]:
                del self._cache[key]

    def clear_prefix(self, namespace: str, prefix: str) -> None:
        with self._lock:
            for key in [
                k
                for k in self._cache
                if k[0] == namespace
                and isinstance(k[1], str)
                and k[1].startswith(prefix)
            ]:
                del self._cache[key]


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
