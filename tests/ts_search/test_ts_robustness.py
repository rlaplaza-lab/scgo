"""Robustness tests for TS search: OOM handling and malformed metadata."""

from __future__ import annotations

import json

import pytest

from scgo.ts_search.transition_state_run import run_transition_state_search
from scgo.ts_search.ts_network import save_ts_network_metadata
from tests.helpers import create_cu2_ts_searches_dir


def test_save_ts_network_metadata_skips_malformed_success(tmp_path):
    """A `status=='success'` entry missing numeric fields should be skipped."""
    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "reactant_energy": -5.0,
            "product_energy": -4.8,
            "ts_energy": None,  # malformed
            "barrier_height": None,
            "neb_converged": True,
            "n_images": 5,
        },
        {
            "pair_id": "1_2",
            "status": "success",
            "reactant_energy": -4.8,
            "product_energy": -4.6,
            "ts_energy": -4.3,
            "barrier_height": 0.5,
            "neb_converged": True,
            "n_images": 5,
        },
    ]

    path = save_ts_network_metadata(
        ts_results, str(tmp_path), composition=["Cu", "Cu", "Cu"], minima_count=3
    )

    with open(path) as f:
        meta = json.load(f)

    # The malformed successful entry should be skipped
    assert meta["statistics"]["successful_ts"] == 1
    assert len(meta["ts_connections"]) == 1


def test_run_transition_state_search_handles_cuda_oom(tmp_path, monkeypatch):
    """Simulate a per-pair CUDA OOM and ensure the campaign continues and
    GPU cleanup is attempted. This test sets up a minimal mock DB locally.
    """
    create_cu2_ts_searches_dir(tmp_path, n_minima=2)

    def fake_find_transition_state(*args, **kwargs):
        raise RuntimeError(
            "CUDA out of memory [scgo-simulated-failure]. Tried to allocate ..."
        )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    cleaned = {"called": False}

    def fake_cleanup(logger=None):
        cleaned["called"] = True

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.release_gpu_memory", fake_cleanup
    )

    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        verbosity=0,
        max_pairs=1,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
    )

    assert isinstance(results, list)
    assert any(r.get("status") == "failed" for r in results)
    assert cleaned["called"] is True
    for r in results:
        ts = r.get("transition_state")
        if ts is not None:
            assert ts.calc is None


def test_pairwise_cleanup_even_without_errors(tmp_path, monkeypatch):
    """GPU cleanup should be attempted after every pair, not only on OOMs.

    We simulate a minimal two-pair search and verify our patched
    `release_gpu_memory` hook is invoked once per pair. This regression test
    guards against future edits that accidentally remove the unconditional
    cleanup added after prior regression investigations.
    """
    create_cu2_ts_searches_dir(tmp_path, n_minima=3)

    calls = {"count": 0}

    def fake_cleanup(logger=None):
        calls["count"] += 1

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.release_gpu_memory", fake_cleanup
    )

    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        verbosity=0,
        max_pairs=2,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
    )

    assert len(results) == 2
    assert calls["count"] >= 2


def test_transition_state_results_do_not_retain_calculators(tmp_path):
    """Returned ts_results must not carry an attached calculator object."""
    create_cu2_ts_searches_dir(tmp_path, n_minima=3)
    params = {"calculator": "EMT", "calculator_kwargs": {}}
    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=tmp_path,
        params=params,
        verbosity=0,
        max_pairs=3,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
    )
    assert isinstance(results, list)
    assert len(results) > 0
    checked = 0
    for r in results:
        for key in ("transition_state", "reactant_structure", "product_structure"):
            atoms = r.get(key)
            if atoms is not None:
                assert atoms.calc is None
                checked += 1
    assert checked >= 1


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_gpu_memory_does_not_grow(tmp_path, monkeypatch):
    """Repeated campaigns with a GPU-backed dummy calculator should not leak.

    This test monkeypatches ``get_calculator_class`` to return a simple
    ASE calculator that allocates a multi-MB CUDA tensor in its constructor.
    We verify via ``weakref.ref`` that calculator instances are garbage-collected
    and that GPU memory immediately after two successive runs stays strictly
    bounded (well below a single leaked tensor).
    """
    import gc
    import weakref

    import torch
    from ase.calculators.emt import EMT

    from scgo.utils.run_helpers import get_calculator_class as _orig_get

    create_cu2_ts_searches_dir(tmp_path, n_minima=2)
    instantiated = {"count": 0}
    refs: list[weakref.ref] = []

    class GpuDummy(EMT):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            instantiated["count"] += 1
            refs.append(weakref.ref(self))
            if torch.cuda.is_available():
                # Allocate an 8 MB tensor so any leaked instance exceeds the delta cap.
                self._buf = torch.zeros(2_000_000, dtype=torch.float32, device="cuda")

    def fake_get(name):
        if name == "GPUDUMMY":
            return GpuDummy
        return _orig_get(name)

    monkeypatch.setattr("scgo.utils.run_helpers.get_calculator_class", fake_get)
    # transition_state_run imports the function directly, so patch its copy too
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_calculator_class", fake_get
    )

    params = {"calculator": "GPUDUMMY", "calculator_kwargs": {}}

    # baseline memory
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    res1 = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params=params,
        verbosity=0,
        max_pairs=1,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
    )
    gc.collect()
    torch.cuda.synchronize()
    mid = torch.cuda.memory_allocated()
    assert all(ref() is None for ref in refs), "GpuDummy leaked after first run"

    res2 = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params=params,
        verbosity=0,
        max_pairs=1,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
    )
    gc.collect()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    assert all(ref() is None for ref in refs), "GpuDummy leaked after second run"

    assert len(res1) > 0
    assert len(res2) > 0
    assert instantiated["count"] >= 2
    assert len(refs) == instantiated["count"]
    # Tighter than the 8 MB per-instance tensor so a single retained instance fails.
    assert mid <= before + 2_000_000
    assert after <= before + 2_000_000
