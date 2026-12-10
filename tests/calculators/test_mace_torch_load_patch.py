"""Scoped, thread-safe torch.load patch for MACE checkpoint loading."""

from __future__ import annotations

import threading

import torch


def test_torch_load_weights_only_false_restores_original() -> None:
    from scgo.calculators.mace_helpers import torch_load_weights_only_false

    original = torch.load
    seen: list[bool | None] = []

    def _probe(*args, **kwargs):
        seen.append(kwargs.get("weights_only"))
        return {"ok": True}

    torch.load = _probe  # type: ignore[assignment,method-assign]
    try:
        with torch_load_weights_only_false():
            assert torch.load is not _probe
            torch.load("ignored")  # type: ignore[call-arg]
            torch.load("explicit", weights_only=True)  # type: ignore[call-arg]
            assert seen == [False, True]
        assert torch.load is _probe
    finally:
        torch.load = original  # type: ignore[method-assign]
    assert torch.load is original


def test_torch_load_weights_only_false_is_thread_scoped_and_concurrent_safe() -> None:
    """Only threads inside the context get weights_only=False; patch never leaks."""
    from scgo.calculators.mace_helpers import torch_load_weights_only_false

    original = torch.load
    results: dict[str, bool | None] = {}
    in_ctx = threading.Event()
    outside_done = threading.Event()
    both_entered = threading.Barrier(2)

    def _probe(tag, **kwargs):
        results[tag] = kwargs.get("weights_only")
        return {"ok": True}

    torch.load = _probe  # type: ignore[assignment,method-assign]
    try:

        def _worker_inside():
            with torch_load_weights_only_false():
                in_ctx.set()
                outside_done.wait(timeout=5.0)
                torch.load("inside_a")  # type: ignore[call-arg]

        def _worker_outside():
            in_ctx.wait(timeout=5.0)
            torch.load("outside_b")  # type: ignore[call-arg]
            outside_done.set()

        t1 = threading.Thread(target=_worker_inside)
        t2 = threading.Thread(target=_worker_outside)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert results["inside_a"] is False
        assert results["outside_b"] is None
        assert torch.load is _probe

        # Interleaved concurrent entry/exit across two threads must still restore _probe.
        def _concurrent_nested(tag: str):
            with torch_load_weights_only_false():
                both_entered.wait(timeout=5.0)
                with torch_load_weights_only_false():
                    torch.load(f"{tag}_inner")  # type: ignore[call-arg]
                torch.load(f"{tag}_outer")  # type: ignore[call-arg]

        t3 = threading.Thread(target=_concurrent_nested, args=("t3",))
        t4 = threading.Thread(target=_concurrent_nested, args=("t4",))
        t3.start()
        t4.start()
        t3.join(timeout=5.0)
        t4.join(timeout=5.0)

        assert results["t3_inner"] is False
        assert results["t3_outer"] is False
        assert results["t4_inner"] is False
        assert results["t4_outer"] is False
        assert torch.load is _probe
    finally:
        torch.load = original  # type: ignore[method-assign]
    assert torch.load is original
