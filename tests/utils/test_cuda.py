"""CUDA out-of-memory classification and the single GPU-release helper."""

import sys

import pytest

from scgo.exceptions import SCGORuntimeError
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory


class OutOfMemoryError(RuntimeError):
    """Stand-in for a CUDA out-of-memory message."""


def test_is_cuda_oom_error_matches_torch_and_warp_messages():
    assert is_cuda_oom_error(OutOfMemoryError("CUDA out of memory"))
    assert is_cuda_oom_error(
        RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    )
    assert is_cuda_oom_error(
        RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    )
    wrapped = SCGORuntimeError(
        "TorchSim relaxation ran out of GPU memory during optimization."
    )
    assert is_cuda_oom_error(wrapped)
    chained = SCGORuntimeError("relax failed")
    chained.__cause__ = RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    assert is_cuda_oom_error(chained)


def test_is_cuda_oom_error_ignores_cpu_and_unrelated_failures():
    assert not is_cuda_oom_error(
        RuntimeError("Failed to allocate 108 bytes on device 'cpu'")
    )
    assert not is_cuda_oom_error(
        OutOfMemoryError("DefaultCPUAllocator: not enough memory")
    )
    assert not is_cuda_oom_error(RuntimeError("MPS backend out of memory"))
    assert not is_cuda_oom_error(OutOfMemoryError("out of memory"))
    assert not is_cuda_oom_error(RuntimeError("neighbor list failed"))
    assert not is_cuda_oom_error(ValueError("max_metric 10"))


def test_is_cuda_oom_error_follows_implicit_context_not_suppressed_context():
    try:
        raise RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    except RuntimeError:
        try:
            raise RuntimeError("relax failed")
        except RuntimeError as wrapped:
            implicit = wrapped
    assert is_cuda_oom_error(implicit)

    try:
        raise RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    except RuntimeError:
        try:
            raise RuntimeError("relax failed") from None
        except RuntimeError as wrapped:
            suppressed = wrapped
    assert not is_cuda_oom_error(suppressed)

    explicit_other = RuntimeError("neighbor list failed")
    explicit_other.__cause__ = RuntimeError("unrelated")
    explicit_other.__context__ = RuntimeError(
        "Failed to allocate 108 bytes on device 'cuda:0'"
    )
    explicit_other.__suppress_context__ = True
    assert not is_cuda_oom_error(explicit_other)

    cycle = RuntimeError("neighbor list failed")
    cycle.__cause__ = cycle
    assert not is_cuda_oom_error(cycle)


class _Device:
    def __init__(self, *, is_cuda: bool) -> None:
        self.is_cuda = is_cuda


class _Warp:
    def __init__(self, *, is_cuda: bool = True, enabled: bool = True) -> None:
        self.device = _Device(is_cuda=is_cuda)
        self.enabled = enabled
        self.threshold = 4096
        self.sets: list[int] = []
        self.synced = 0
        self.fail_sync = False
        self.seen_during_sync: list[int] = []
        self.used = 3
        self.high = 4
        self.fail_stats = False

    def get_device(self):
        return self.device

    def is_mempool_enabled(self, device):
        return self.enabled

    def get_mempool_release_threshold(self, device):
        return self.threshold

    def set_mempool_release_threshold(self, device, value):
        self.sets.append(value)
        self.threshold = value

    def synchronize(self):
        self.synced += 1
        self.seen_during_sync.append(self.threshold)
        if self.fail_sync:
            raise RuntimeError("sync failed")

    def get_mempool_used_mem_current(self, device):
        if self.fail_stats:
            raise RuntimeError("stat failed")
        return self.used

    def get_mempool_used_mem_high(self, device):
        if self.fail_stats:
            raise RuntimeError("stat failed")
        return self.high


def _install_warp(monkeypatch, warp: _Warp | None) -> None:
    if warp is None:
        monkeypatch.delitem(sys.modules, "warp", raising=False)
        return
    monkeypatch.setitem(sys.modules, "warp", warp)


def _patch_torch_cuda(monkeypatch, *, queries_raise: bool = False) -> dict[str, int]:
    torch = pytest.importorskip("torch")

    calls = {"synchronize": 0, "empty_cache": 0}

    def _sync():
        calls["synchronize"] += 1

    def _empty():
        calls["empty_cache"] += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if queries_raise:

        def _raise(*_a, **_k):
            raise RuntimeError("cuda query failed")

        monkeypatch.setattr(torch.cuda, "mem_get_info", _raise)
        monkeypatch.setattr(torch.cuda, "memory_allocated", _raise)
        monkeypatch.setattr(torch.cuda, "memory_reserved", _raise)
    else:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (7, 9))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 1)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", _sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", _empty)
    return calls


def test_release_gpu_memory_restores_threshold_after_sync(monkeypatch):
    warp = _Warp()
    _install_warp(monkeypatch, warp)
    calls = _patch_torch_cuda(monkeypatch)

    assert release_gpu_memory() == ""
    report = release_gpu_memory(include_snapshot=True)

    assert warp.seen_during_sync == [0, 0]
    assert warp.threshold == 4096
    assert warp.sets == [0, 4096, 0, 4096]
    assert calls == {"synchronize": 2, "empty_cache": 2}
    assert "torch allocated=1 reserved=2 free=7 total=9" in report
    assert "warp pool used=3 high=4 release_threshold=" in report
    assert " -> " in report


def test_release_gpu_memory_restores_threshold_when_sync_raises(monkeypatch):
    warp = _Warp()
    warp.fail_sync = True
    _install_warp(monkeypatch, warp)
    _patch_torch_cuda(monkeypatch)

    report = release_gpu_memory(include_snapshot=True)

    assert warp.seen_during_sync == [0]
    assert warp.threshold == 4096
    assert isinstance(report, str)
    assert " -> " in report


def test_release_gpu_memory_threshold_zero_only_syncs(monkeypatch):
    warp = _Warp()
    warp.threshold = 0
    _install_warp(monkeypatch, warp)
    _patch_torch_cuda(monkeypatch)

    release_gpu_memory()

    assert warp.sets == []
    assert warp.synced == 1
    assert warp.threshold == 0


@pytest.mark.parametrize(
    ("warp", "synced"),
    [
        (None, 0),
        (_Warp(is_cuda=False), 0),
        (_Warp(enabled=False), 0),
    ],
)
def test_release_gpu_memory_skips_warp_when_pool_is_unavailable(
    monkeypatch, warp, synced
):
    _install_warp(monkeypatch, warp)
    _patch_torch_cuda(monkeypatch)

    report = release_gpu_memory(include_snapshot=True)

    assert " -> " in report
    if warp is not None:
        assert warp.synced == synced
        assert warp.sets == []


def test_release_gpu_memory_survives_a_failing_snapshot(monkeypatch):
    warp = _Warp()
    warp.fail_stats = True
    _install_warp(monkeypatch, warp)
    calls = _patch_torch_cuda(monkeypatch, queries_raise=True)

    report = release_gpu_memory(include_snapshot=True)

    assert calls == {"synchronize": 1, "empty_cache": 1}
    assert warp.synced == 1
    assert warp.threshold == 4096
    assert report == "cuda memory stats unavailable -> cuda memory stats unavailable"


def test_release_gpu_memory_runs_gc_before_pool_and_torch_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scgo.utils.cuda as cuda_mod

    order: list[str] = []

    def _fake_gc() -> int:
        order.append("gc")
        return 0

    monkeypatch.setattr(cuda_mod.gc, "collect", _fake_gc)
    monkeypatch.setattr(cuda_mod, "_release_warp_mempool", lambda: order.append("warp"))
    monkeypatch.setattr(
        cuda_mod, "_release_torch_cache", lambda _logger: order.append("torch")
    )

    release_gpu_memory()
    assert order == ["gc", "warp", "torch"]


def test_release_gpu_memory_handles_missing_torch_and_warp_attribute_error(
    monkeypatch,
):
    class _BrokenWarp:
        def get_device(self):
            raise AttributeError("old warp API")

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "warp", _BrokenWarp())

    report = release_gpu_memory(include_snapshot=True)
    assert report == "cuda memory stats unavailable -> cuda memory stats unavailable"


def test_parse_cuda_device_accepts_int_and_guards_broken_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scgo.utils.cuda as cuda_mod

    assert cuda_mod._parse_cuda_device(0) == (True, 0)
    assert cuda_mod._parse_cuda_device(True) == (False, None)

    class _BrokenTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                raise RuntimeError("driver error")

    monkeypatch.setitem(sys.modules, "torch", _BrokenTorch())
    monkeypatch.delitem(sys.modules, "warp", raising=False)
    assert release_gpu_memory(device=0, include_snapshot=True) == (
        "cuda memory stats unavailable -> cuda memory stats unavailable"
    )


def test_release_gpu_memory_cpu_skips_cuda_and_debug_gates_stats(monkeypatch) -> None:
    import logging

    torch = pytest.importorskip("torch")

    import scgo.utils.cuda as cuda_mod

    warp = _Warp()
    _install_warp(monkeypatch, warp)
    calls = _patch_torch_cuda(monkeypatch)

    report = release_gpu_memory(device="cpu", include_snapshot=True)
    assert report == "cuda memory stats unavailable -> cuda memory stats unavailable"
    assert calls == {"synchronize": 0, "empty_cache": 0}
    assert warp.synced == 0

    stat_calls = {"alloc": 0, "res": 0}

    def _inc_alloc(*_a: object) -> int:
        stat_calls["alloc"] += 1
        return 0

    def _inc_res(*_a: object) -> int:
        stat_calls["res"] += 1
        return 0

    monkeypatch.setattr(torch.cuda, "memory_allocated", _inc_alloc)
    monkeypatch.setattr(torch.cuda, "memory_reserved", _inc_res)
    info_logger = logging.getLogger("test.cuda.info_only")
    info_logger.setLevel(logging.INFO)
    cuda_mod._release_torch_cache(info_logger, device=None)
    assert stat_calls == {"alloc": 0, "res": 0}


@pytest.mark.parametrize(
    "bad_device",
    ["xpu", "xpu:0", "meta", "mps", "cpu", "cuda:-1", "cuda:abc", -1, True, False],
)
def test_release_gpu_memory_strict_cuda_allowlist_skips_non_cuda_devices(
    monkeypatch: pytest.MonkeyPatch, bad_device: object
) -> None:
    torch = pytest.importorskip("torch")

    import scgo.utils.cuda as cuda_mod

    warp = _Warp()
    _install_warp(monkeypatch, warp)
    calls = _patch_torch_cuda(monkeypatch)

    assert cuda_mod._parse_cuda_device(bad_device)[0] is False
    report = release_gpu_memory(device=bad_device, include_snapshot=True)
    assert report == "cuda memory stats unavailable -> cuda memory stats unavailable"
    assert calls == {"synchronize": 0, "empty_cache": 0}
    assert warp.synced == 0

    assert cuda_mod._parse_cuda_device(torch.device("cpu")) == (False, None)
    assert cuda_mod._parse_cuda_device(torch.device("meta")) == (False, None)
    assert cuda_mod._parse_cuda_device(torch.device("cuda")) == (True, None)
    assert cuda_mod._parse_cuda_device(torch.device("cuda", 0)) == (True, 0)
    assert cuda_mod._parse_cuda_device("CUDA:2") == (True, 2)
