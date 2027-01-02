"""Robustness tests for TS search: OOM handling, cleanup, and calculator detachment."""

from __future__ import annotations

import pytest

from scgo.ts_search.transition_state_run import run_transition_state_search
from tests.helpers import create_cu2_ts_searches_dir


def test_run_transition_state_search_handles_cuda_oom(tmp_path, monkeypatch):
    """Per-pair CUDA OOM marks the pair failed and invokes OOM cleanup specifically."""
    create_cu2_ts_searches_dir(tmp_path, n_minima=2)
    events: list[str] = []

    def fake_find_transition_state(*args, **kwargs):
        events.append("oom")
        raise RuntimeError(
            "CUDA out of memory [scgo-simulated-failure]. Tried to allocate ..."
        )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.build_validated_neb_band_from_cfg",
        lambda a, b, *_a, **_k: [a.copy(), b.copy()],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.release_gpu_memory",
        lambda logger=None: events.append("cleanup"),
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

    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert "CUDA out of memory" in str(results[0].get("error", ""))
    oom_idx = events.index("oom")
    # OOM handler must trigger cleanup immediately after the OOM exception.
    assert events[oom_idx + 1] == "cleanup"
    assert all(
        r.get("transition_state") is None or r["transition_state"].calc is None
        for r in results
    )


def test_pairwise_cleanup_even_without_errors(tmp_path, monkeypatch):
    """GPU cleanup runs before every serial pair (not merely at campaign start/end)."""
    create_cu2_ts_searches_dir(tmp_path, n_minima=3)
    events: list[str] = []

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.release_gpu_memory",
        lambda logger=None: events.append("cleanup"),
    )

    def _fake_find(*_a, **kwargs):
        events.append(f"pair:{kwargs['pair_id']}")
        return {
            "pair_id": kwargs["pair_id"],
            "status": "failed",
            "neb_converged": False,
            "error": "stub",
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.build_validated_neb_band_from_cfg",
        lambda a, b, *_a, **_k: [a.copy(), b.copy()],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state", _fake_find
    )
    monkeypatch.setattr(
        "scgo.ts_search.neb_checkpoint.save_neb_result", lambda *_a, **_k: None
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
    pair_indices = [i for i, ev in enumerate(events) if ev.startswith("pair:")]
    assert len(pair_indices) == 2
    # Each pair must be immediately preceded by a per-pair cleanup call.
    assert all(events[idx - 1] == "cleanup" for idx in pair_indices)


def test_transition_state_results_do_not_retain_calculators(tmp_path):
    """Returned ts_results and all prebuilt band images (including interiors) detach calculators."""
    from ase import Atoms
    from ase.calculators.emt import EMT

    from scgo.ts_search.transition_state_run import _run_serial_neb_search
    from tests.ts_search.neb_fixtures import _gas_neb_cfg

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

    # Serial NEB runner must also detach calculators across all prebuilt band images (interiors too).
    band = [
        Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]])
        for d in (2.3, 2.5, 2.7, 2.9, 3.1)
    ]
    minima = [(0.0, band[0].copy()), (0.1, band[-1].copy())]
    cfg = _gas_neb_cfg(neb_n_images=3, neb_fmax=0.5, neb_steps=2, neb_climb=False)
    _run_serial_neb_search(
        [(0, 1)],
        minima,
        neb_cfg=cfg,
        run_dir=tmp_path / "serial_detach",
        calculator_class=EMT,
        calculator_kwargs={},
        rng=None,
        use_torchsim=False,
        verbosity=0,
        prebuilt_bands={(0, 1): band},
    )
    assert all(img.calc is None for img in band)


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
