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


def test_neb_resume_gates_and_validation_regressions(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """NEB resume checks mic/align/perturb/calculator_identity; pair & interpolation gates validate strictly."""
    import logging
    from types import SimpleNamespace
    from typing import Any

    import numpy as np
    from ase import Atoms
    from ase.build import fcc111

    from scgo.exceptions import SCGOValidationError
    from scgo.pair_selection_defaults import resolve_pair_selection_gates
    from scgo.param_presets import get_low_effort_ts_search_params
    from scgo.ts_search import transition_state_io as ts_io
    from scgo.ts_search.neb_alignment import (
        align_and_polish_frozen_core_pair,
        align_product_for_neb,
    )
    from scgo.ts_search.neb_checkpoint import (
        _band_definition_matches,
        resume_completed_pair,
        save_neb_result,
    )
    from scgo.ts_search.neb_interpolation import (
        interpolate_path,
        resolve_neb_band_params,
    )
    from scgo.ts_search.parallel_neb import run_parallel_neb_search
    from scgo.ts_search.transition_state import find_transition_state
    from scgo.utils.comparators import PureInteratomicDistanceComparator
    from scgo.utils.ts_runner_kwargs import (
        NebRunConfig,
        _coerce_neb_field,
        calculator_identity_from_params,
        normalize_neb_interpolation_method,
        resolve_ts_neb_knobs,
    )

    saved = {
        "n_images": 5,
        "spring_constant": 0.1,
        "neb_steps": 50,
        "interpolation_method": "idpp",
        "neb_interpolation_mic": True,
        "align_endpoints": True,
        "perturb_sigma": 0.05,
        "climb": True,
        "neb_tangent_method": "improvedtangent",
        "use_torchsim": False,
    }
    assert _band_definition_matches(
        saved,
        neb_interpolation_mic=True,
        neb_align_endpoints=True,
        neb_perturb_sigma=0.05,
    )
    assert not _band_definition_matches(saved, neb_interpolation_mic=False)
    assert not _band_definition_matches(saved, neb_align_endpoints=False)
    assert not _band_definition_matches(saved, neb_perturb_sigma=0.0)

    assert normalize_neb_interpolation_method("Idpp") == "idpp"
    assert normalize_neb_interpolation_method(" LINEAR ") == "linear"
    assert _coerce_neb_field("neb_interpolation_method", "Idpp") == "idpp"
    for fn in (
        lambda: normalize_neb_interpolation_method("ipdd"),
        lambda: _coerce_neb_field("neb_interpolation_method", "ipdd"),
    ):
        with pytest.raises(SCGOValidationError, match="neb_interpolation_method"):
            fn()

    a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    a2 = Atoms("Pt2", positions=[[0, 0, 0], [3.2, 0, 0]], cell=[12, 12, 12])
    with pytest.raises(SCGOValidationError, match="neb_interpolation_method"):
        interpolate_path(a1, a2, n_images=3, method="ipdd")
    for bad_imgs in (0, -2, True):
        with pytest.raises(SCGOValidationError, match="neb_n_images"):
            resolve_neb_band_params(a1, a2, neb_n_images=bad_imgs)

    for bad in (0, -1, False):
        with pytest.raises(SCGOValidationError, match="max_pairs"):
            get_low_effort_ts_search_params(system_type="gas_cluster", max_pairs=bad)
        with pytest.raises(SCGOValidationError, match="max_pairs"):
            ts_io.resolve_ts_pair_select_cap(bad)
    with pytest.raises(SCGOValidationError, match="max_pairs"):
        ts_io.select_structure_pairs([(0.0, a1), (0.1, a2)], max_pairs=0, use_mic=False)

    with pytest.raises(SCGOValidationError, match="pair_core_rms_min"):
        resolve_pair_selection_gates(
            surface_aware=False,
            adsorbate_aware=True,
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            pair_core_rms_min=2.0,
            pair_core_rms_max=0.5,
        )
    with pytest.raises(SCGOValidationError, match="pair_ads_hop_min"):
        resolve_pair_selection_gates(
            surface_aware=False,
            adsorbate_aware=True,
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            pair_ads_hop_min=3.0,
            pair_ads_hop_max=1.0,
        )

    # Calculator-identity mismatch invalidates cached NEB resume.
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10])
    minima = [(-1.0, h2.copy()), (-1.0, h2.copy())]
    id_a = calculator_identity_from_params("MACE", {"model_name": "small"})
    id_b = calculator_identity_from_params("MACE", {"model_name": "large"})
    knobs = resolve_ts_neb_knobs(
        "gas_cluster", {"neb_n_images": 5, "neb_spring_constant": 0.1, "neb_steps": 50}
    )
    cfg_a = NebRunConfig.from_resolved_knobs(
        knobs, require_first_order_saddle=False, calculator_identity=id_a
    )
    cfg_b = NebRunConfig.from_resolved_knobs(
        knobs, require_first_order_saddle=False, calculator_identity=id_b
    )
    res: dict[str, Any] = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "system_type": "gas_cluster",
        "n_images": 5,
        "spring_constant": 0.1,
        "fmax": cfg_a.neb_fmax,
        "neb_steps": 50,
        "interpolation_method": cfg_a.neb_interpolation_method,
        "climb": cfg_a.neb_climb,
        "align_endpoints": cfg_a.neb_align_endpoints,
        "perturb_sigma": cfg_a.neb_perturb_sigma,
        "neb_interpolation_mic": cfg_a.neb_interpolation_mic,
        "neb_tangent_method": cfg_a.neb_tangent_method,
        "ts_target_mode": cfg_a.ts_target_mode,
        "freeze_core_geometry": False,
        "calculator_identity": id_a,
        "reactant_energy": -1.0,
        "product_energy": -1.0,
        "ts_energy": -0.5,
        "barrier_height": 0.5,
        "ts_image_index": 2,
        "use_torchsim": False,
        "reactant_structure": h2.copy(),
        "product_structure": h2.copy(),
        "transition_state": h2.copy(),
        "minima_indices": [0, 1],
        "minima_provenance": [{"energy": -1.0}, {"energy": -1.0}],
    }
    neb_dir = tmp_path / "neb_id"
    save_neb_result(res, str(neb_dir), "0_1")
    assert (
        resume_completed_pair(neb_dir, "0_1", minima, 0, 1, neb_cfg=cfg_a) is not None
    )
    assert resume_completed_pair(neb_dir, "0_1", minima, 0, 1, neb_cfg=cfg_b) is None

    # surface_cell_remap=False disables lattice-vector remapping; True enables it.
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    n_s = len(slab)
    z0 = float(slab.positions[:, 2].max()) + 2.0
    a = slab.copy() + Atoms("Pt2", positions=[[0.5, 0.5, z0], [3.0, 0.5, z0]])
    shift = np.asarray(slab.cell[0], dtype=float)
    b = slab.copy() + Atoms(
        "Pt2",
        positions=[
            [0.5 + shift[0], 0.5 + shift[1], z0],
            [3.0 + shift[0], 0.5 + shift[1], z0],
        ],
    )
    pos_remap, _ = align_product_for_neb(
        a,
        b.get_positions(),
        n_slab=n_s,
        surface_cell_remap=True,
        allow_symmetry_copies=False,
    )
    pos_no_remap, _ = align_product_for_neb(
        a,
        b.get_positions(),
        n_slab=n_s,
        surface_cell_remap=False,
        allow_symmetry_copies=False,
    )
    assert np.allclose(pos_remap[n_s:], a.positions[n_s:], atol=1e-6)
    assert np.allclose(pos_no_remap[n_s:], b.positions[n_s:], atol=1e-6)

    # TorchSim NEB rejects non-default neb_tangent_method.
    h2b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], cell=[10, 10, 10])
    bad_cfg = NebRunConfig.from_resolved_knobs(
        resolve_ts_neb_knobs("gas_cluster", {"neb_tangent_method": "aseneb"}),
        require_first_order_saddle=False,
    )
    with pytest.raises(SCGOValidationError, match="neb_tangent_method"):
        run_parallel_neb_search(
            [(0, 1)],
            [(0.0, h2), (0.0, h2b)],
            neb_cfg=bad_cfg,
            run_dir=tmp_path / "pneb_bad_tangent",
            rng=None,
            relaxer=SimpleNamespace(),
            verbosity=0,
        )
    with pytest.raises(SCGOValidationError, match="neb_tangent_method"):
        find_transition_state(
            h2,
            h2b,
            calculator=None,
            output_dir=str(tmp_path / "ts_bad_tangent"),
            pair_id="0_1",
            use_torchsim=True,
            neb_tangent_method="aseneb",
            relaxer=SimpleNamespace(),
            verbosity=0,
        )

    # align_and_polish_frozen_core_pair temporarily syncs relaxer.force_tol.
    seen_tols: list[float] = []

    class _TolSpyRelaxer:
        force_tol = 0.05
        preserve_frame = False

        def relax_batch(
            self, batch: list[Atoms], **_kw: Any
        ) -> list[tuple[float, Atoms]]:
            seen_tols.append(self.force_tol)
            return [(-1.0, img.copy()) for img in batch]

    spy = _TolSpyRelaxer()
    r_core = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 0, 2.0], [1.2, 0, 2.97]],
        cell=[12, 12, 12],
    )
    p_core = r_core.copy()
    p_core.positions[0, 0] += 0.05
    p_core.positions[2:, 0] += 0.3
    stub_cfg: Any = SimpleNamespace(
        freeze_core_geometry=True,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        n_slab=0,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        neb_fmax=0.4,
    )
    align_and_polish_frozen_core_pair(r_core, p_core, stub_cfg, relaxer=spy)
    assert seen_tols and seen_tols[0] == pytest.approx(0.4)
    assert spy.force_tol == pytest.approx(0.05)

    # Similarity errors surface in skip diagnostics.
    monkeypatch.setattr(
        PureInteratomicDistanceComparator,
        "get_differences",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom similarity")),
    )
    with caplog.at_level(logging.WARNING, logger="scgo.ts_search.transition_state_io"):
        pairs = ts_io.select_structure_pairs([(0.0, a1), (0.1, a2)], use_mic=False)
    assert pairs == []
    assert any("similarity_error=1" in rec.message for rec in caplog.records)
