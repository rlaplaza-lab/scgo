"""CUDA / GPU runtime helpers used across calculators and TS search."""

from __future__ import annotations

import contextlib
import gc
import logging
import sys
import traceback
from typing import Any


def is_cuda_oom_error(exc: BaseException) -> bool:
    """True if ``exc`` is a CUDA OOM (message); no torch import.

    Warp's CUDA memory pool reports a failed ``cudaMallocAsync`` as
    ``Failed to allocate N bytes on device 'cuda:0'``. The words "out of
    memory" are printed by the native runtime and are not part of that
    exception. A CPU allocation failure uses ``device 'cpu'`` and is ignored.
    The message must name CUDA or a GPU: CPU and CUDA share ``OutOfMemoryError``.

    The walk follows ``__cause__`` when set, otherwise ``__context__`` when
    that context is not suppressed.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _exception_text_is_cuda_oom(current):
            return True
        current = _next_exception(current)
    return False


def clear_oom_traceback(exc: BaseException) -> str:
    """Capture ``str(exc)`` and clear traceback frames so GPU tensors can be freed."""
    msg = str(exc)
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current = _next_exception(current)
    return msg


def _next_exception(exc: BaseException) -> BaseException | None:
    if exc.__cause__ is not None:
        return exc.__cause__
    if exc.__context__ is not None and not exc.__suppress_context__:
        return exc.__context__
    return None


def _exception_text_is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    if ("cuda" in text or "gpu" in text) and (
        "out of memory" in text or "out of gpu memory" in text
    ):
        return True
    return "failed to allocate" in text and "device 'cuda" in text


_CUDA_HELPER_ERRORS = (AttributeError, RuntimeError, ValueError, OSError)


def _parse_cuda_device(device: object | None) -> tuple[bool, int | None]:
    """Validate ``device`` against a strict CUDA allowlist -> ``(is_cuda, idx)``."""
    if device is None:
        return True, None
    if isinstance(device, bool):
        return False, None
    if isinstance(device, int):
        return (True, device) if device >= 0 else (False, None)
    if isinstance(device, str):
        text = device.strip().lower()
        if text == "cuda":
            return True, None
        if text.startswith("cuda:"):
            suffix = text.split(":", 1)[1].strip()
            if suffix.isascii() and suffix.isdigit():
                return True, int(suffix)
        return False, None
    torch = sys.modules.get("torch")
    torch_device_cls = getattr(torch, "device", None) if torch is not None else None
    if isinstance(torch_device_cls, type) and isinstance(device, torch_device_cls):
        if getattr(device, "type", None) != "cuda":
            return False, None
        idx = getattr(device, "index", None)
        if idx is None:
            return True, None
        if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
            return True, idx
        return False, None
    return False, None


def _cuda_memory_snapshot(device: object | None = None) -> str:
    """One line of PyTorch and Warp allocator stats, or a short fallback."""
    parts: list[str] = []
    torch_line = _torch_memory_line(device=device)
    if torch_line is not None:
        parts.append(torch_line)
    warp_line = _warp_memory_line(device=device)
    if warp_line is not None:
        parts.append(warp_line)
    if not parts:
        return "cuda memory stats unavailable"
    return "; ".join(parts)


def _torch_memory_line(device: object | None = None) -> str | None:
    is_cuda, dev_idx = _parse_cuda_device(device)
    if not is_cuda:
        return None
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        if dev_idx is None:
            free, total = torch.cuda.mem_get_info()
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
        else:
            free, total = torch.cuda.mem_get_info(dev_idx)
            allocated = torch.cuda.memory_allocated(dev_idx)
            reserved = torch.cuda.memory_reserved(dev_idx)
    except _CUDA_HELPER_ERRORS:
        return None
    return f"torch allocated={allocated} reserved={reserved} free={free} total={total}"


def _warp_memory_line(device: object | None = None) -> str | None:
    is_cuda, dev_idx = _parse_cuda_device(device)
    if not is_cuda:
        return None
    warp = sys.modules.get("warp")
    if warp is None:
        return None
    try:
        wp_dev = (
            warp.get_device() if dev_idx is None else warp.get_device(f"cuda:{dev_idx}")
        )
        if not wp_dev.is_cuda or not warp.is_mempool_enabled(wp_dev):
            return None
        return (
            "warp pool used="
            f"{warp.get_mempool_used_mem_current(wp_dev)} "
            f"high={warp.get_mempool_used_mem_high(wp_dev)} "
            f"release_threshold={warp.get_mempool_release_threshold(wp_dev)}"
        )
    except _CUDA_HELPER_ERRORS:
        return None


def _release_warp_mempool(device: object | None = None) -> None:
    """Return unused Warp CUDA-pool blocks to the driver.

    PyTorch's caching allocator and Warp's pool take memory from the same
    device. A later Warp allocation of a few dozen bytes fails when the
    driver has only a small gap left, even if PyTorch's reserved cache is
    idle. Synchronizing with a zero release threshold gives that gap back.
    The caller's threshold is restored, including when ``synchronize`` raises.
    """
    is_cuda, dev_idx = _parse_cuda_device(device)
    if not is_cuda:
        return
    warp = sys.modules.get("warp")
    if warp is None:
        return
    try:
        wp_dev = (
            warp.get_device() if dev_idx is None else warp.get_device(f"cuda:{dev_idx}")
        )
        if not wp_dev.is_cuda or not warp.is_mempool_enabled(wp_dev):
            return
        previous = warp.get_mempool_release_threshold(wp_dev)
    except _CUDA_HELPER_ERRORS:
        return
    try:
        if previous != 0:
            warp.set_mempool_release_threshold(wp_dev, 0)
        sync_dev = getattr(warp, "synchronize_device", None)
        if dev_idx is not None and callable(sync_dev):
            sync_dev(wp_dev)
        else:
            warp.synchronize()
    except _CUDA_HELPER_ERRORS:
        return
    finally:
        if previous != 0:
            with contextlib.suppress(*_CUDA_HELPER_ERRORS):
                warp.set_mempool_release_threshold(wp_dev, previous)


_CUDA_FRAGMENTATION_WARN_BYTES = 100_000_000


def _release_torch_cache(logger: Any | None, device: object | None = None) -> None:
    """Drop PyTorch's caching allocator."""
    is_cuda, dev_idx = _parse_cuda_device(device)
    if not is_cuda:
        return
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if not torch.cuda.is_available():
            return
    except _CUDA_HELPER_ERRORS:
        return
    with contextlib.suppress(*_CUDA_HELPER_ERRORS):
        if dev_idx is None:
            torch.cuda.synchronize()
        else:
            torch.cuda.synchronize(dev_idx)
    with contextlib.suppress(*_CUDA_HELPER_ERRORS):
        torch.cuda.empty_cache()
    if logger is not None and logger.isEnabledFor(logging.DEBUG):
        with contextlib.suppress(*_CUDA_HELPER_ERRORS):
            allocated = (
                torch.cuda.memory_allocated()
                if dev_idx is None
                else torch.cuda.memory_allocated(dev_idx)
            )
            reserved = (
                torch.cuda.memory_reserved()
                if dev_idx is None
                else torch.cuda.memory_reserved(dev_idx)
            )
            logger.debug(
                "Post-cleanup CUDA memory: allocated=%s reserved=%s",
                allocated,
                reserved,
            )
            if reserved - allocated > _CUDA_FRAGMENTATION_WARN_BYTES:
                logger.debug(
                    "CUDA fragmentation detected: reserved-allocated=%s bytes",
                    reserved - allocated,
                )


def release_gpu_memory(
    logger: Any | None = None,
    *,
    device: object | None = None,
    include_snapshot: bool = False,
) -> str:
    """Collect Python garbage, then release the Warp pool and PyTorch cache.

    Returns ``before -> after`` when ``include_snapshot`` is True (or ``""``
    when skipped). Warp's release threshold is restored even when sync fails.
    """
    dev_kw: dict[str, object] = {} if device is None else {"device": device}
    before = _cuda_memory_snapshot(**dev_kw) if include_snapshot else ""
    disp_mod = sys.modules.get("scgo.calculators.dispersion")
    if disp_mod is not None:
        clear_d3 = getattr(disp_mod, "clear_d3_parameter_cache", None)
        if callable(clear_d3):
            clear_d3()
    gc.collect()
    _release_warp_mempool(**dev_kw)
    _release_torch_cache(logger, **dev_kw)
    if not include_snapshot:
        return ""
    after = _cuda_memory_snapshot(**dev_kw)
    return f"{before} -> {after}"
