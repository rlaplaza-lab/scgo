"""Zero-dependency thread-safe LRU caches shared across SCGO."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from scgo.database.constants import DEFAULT_UNIFIED_CACHE_MAX_SIZE
from scgo.exceptions import SCGOValidationError

__all__ = [
    "BoundedLRUCache",
    "UnifiedCache",
    "get_global_cache",
]

_K = TypeVar("_K")
_V = TypeVar("_V")
_CACHE_MISSING: Any = object()


class BoundedLRUCache(Generic[_K, _V]):
    """Thread-safe bounded LRU cache backed by ``OrderedDict``."""

    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = max(1, int(maxsize))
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
        self._cache: OrderedDict[tuple[str, Any], Any] = OrderedDict()
        self._lock = threading.Lock()
        self._max_size = max_size
        self._inflight: dict[tuple[str, Any], threading.Event] = {}

    def get(self, namespace: str, key: Any, default: Any = None) -> Any:
        cache_key = (namespace, key)
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]
            return default

    def set(self, namespace: str, key: Any, value: Any) -> None:
        cache_key = (namespace, key)
        with self._lock:
            self._cache[cache_key] = value
            self._cache.move_to_end(cache_key)
            if len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def get_or_compute(
        self, namespace: str, key: Any, compute_func: Callable[[], Any]
    ) -> Any:
        cache_key = (namespace, key)
        while True:
            with self._lock:
                if cache_key in self._cache:
                    self._cache.move_to_end(cache_key)
                    return self._cache[cache_key]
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
                    self._cache[cache_key] = value
                    self._cache.move_to_end(cache_key)
                    if len(self._cache) > self._max_size:
                        self._cache.popitem(last=False)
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
