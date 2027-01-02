"""Tests for TorchSim helper functionality.

These tests verify the TorchSimBatchRelaxer interface. torch-sim-atomistic is a
mandatory dependency, so the native autobatching API is always importable. GPU
tests are gated behind ``requires_cuda`` and run on the Kaggle GPU CI (see
.github/workflows/kaggle-gpu.yml).
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.calculators.conftest import (
    FakeAutoBatcher,
    make_bare_relaxer,
    make_dummy_torchsim_model,
    patch_fake_cuda_vram,
    patch_module_tree,
    patch_mps_available,
    patch_release_gpu_memory,
)


def test_try_extract_torchsim_model_from_mace_calculator() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from scgo.calculators.mace_helpers import (
        try_extract_torchsim_model_from_mace_calculator,
    )

    model = object()
    calc = MagicMock(spec=["_inner"])
    calc._inner = MagicMock(models=[model])
    assert try_extract_torchsim_model_from_mace_calculator(calc) is model

    # Raw ASE MACECalculator (no _inner attribute) shares its live model directly.
    raw_mace_calc: Any = SimpleNamespace(models=[model])
    assert try_extract_torchsim_model_from_mace_calculator(raw_mace_calc) is model
    raw_single_attr: Any = SimpleNamespace(model=model)
    assert try_extract_torchsim_model_from_mace_calculator(raw_single_attr) is model
    empty_ns: Any = SimpleNamespace()
    assert try_extract_torchsim_model_from_mace_calculator(empty_ns) is None


@pytest.mark.requires_mace
def test_torchsim_basic_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test basic TorchSimBatchRelaxer initialization without downloading weights."""
    import torch
    from torch_sim.models.interface import SumModel

    from scgo.calculators import torchsim_models as tm
    from scgo.calculators.dispersion import R2SCAN_D3BJ_A1
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(
        tm, "load_default_mace_model", lambda *_a, **_k: make_dummy_torchsim_model()
    )

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        mace_model_name="mace_matpes_0",
        force_tol=0.05,
        max_steps=10,
    )
    assert relaxer.device == torch.device("cpu")
    assert relaxer.force_tol == pytest.approx(0.05, rel=1e-6)
    assert relaxer.max_steps == 10
    assert relaxer.dispersion_xc == "r2scan"
    assert isinstance(relaxer.model, SumModel)
    assert relaxer.model.models[1].a1 == pytest.approx(R2SCAN_D3BJ_A1)
    assert relaxer.model.models[1].compute_stress is False

    bare = TorchSimBatchRelaxer(
        device="cpu",
        mace_model_name="mace_matpes_0",
        dispersion_xc=None,
        max_steps=1,
    )
    assert bare.dispersion_xc is None
    assert not isinstance(bare.model, SumModel)


class _StubModel:
    """Minimal stand-in for a torch-sim model; avoids MACE/UMA downloads in unit tests."""


class _FakeState:
    def __init__(
        self,
        energy: Any = 1.0,
        *,
        atoms: list[Any] | None = None,
        forces: Any = None,
        system_extras: dict[str, Any] | None = None,
    ) -> None:
        import torch

        self.energy = (
            energy
            if isinstance(energy, torch.Tensor)
            else torch.tensor([float(energy)])
        )
        self._atoms = atoms
        if forces is not None:
            self.forces = forces
        if system_extras is not None:
            self.system_extras = system_extras

    def to_atoms(self) -> list[Any]:
        from ase import Atoms

        return (
            [a.copy() for a in self._atoms]
            if self._atoms is not None
            else [Atoms("H", positions=[[0.0, 0.0, 0.0]])]
        )


class _FakeTS:
    def __init__(
        self,
        *,
        on_optimize: Any = None,
        on_static: Any = None,
        forbid_optimize: bool = False,
        assert_no_optimizer: bool = False,
        captured: dict[str, Any] | None = None,
        calls: dict[str, int] | None = None,
    ) -> None:
        self._on_optimize, self._on_static = on_optimize, on_static
        self._forbid_optimize = forbid_optimize
        self._assert_no_optimizer = assert_no_optimizer
        self._captured, self._calls = captured, calls

    @staticmethod
    def generate_force_convergence_fn(**_kwargs: Any) -> Any:
        return None

    def static(self, **kwargs: Any) -> list[dict[str, Any]]:
        import torch

        if self._calls is not None:
            self._calls["static"] = self._calls.get("static", 0) + 1
        if self._assert_no_optimizer:
            assert "optimizer" not in kwargs
        if self._captured is not None:
            self._captured["autobatcher"] = kwargs["autobatcher"]
        if self._on_static is not None:
            return self._on_static(kwargs)
        items = (
            kwargs["system"]
            if isinstance(kwargs["system"], list)
            else [kwargs["system"]]
        )
        return [
            {
                "potential_energy": torch.tensor([1.5]),
                "forces": torch.zeros((len(it) if hasattr(it, "__len__") else 1, 3)),
            }
            for it in items
        ]

    def optimize(self, **kwargs: Any) -> Any:
        if self._calls is not None:
            self._calls["optimize"] = self._calls.get("optimize", 0) + 1
        if self._forbid_optimize:
            raise AssertionError("optimize must not be used for steps=0")
        return self._on_optimize(kwargs) if self._on_optimize else _FakeState()

    def initialize_state(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unused in this stub path")


def _make_fake_mace_model_cls(*, cast_in_place: bool = False) -> type[Any]:
    class _FakeMaceModel:
        def __init__(
            self,
            *,
            model: Any,
            device: Any,
            dtype: Any,
            compute_forces: bool,
            compute_stress: bool,
        ) -> None:
            self.model = model.to(dtype=dtype) if cast_in_place else model
            self.device, self.dtype = device, dtype
            self.compute_forces, self.compute_stress = compute_forces, compute_stress

    return _FakeMaceModel


def _patch_bare_relaxer_env(
    monkeypatch: pytest.MonkeyPatch,
    relaxer: Any,
    fake_ts: Any,
) -> None:
    relaxer._ts = fake_ts
    monkeypatch.setattr(
        "scgo.calculators.torchsim_constraints.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )


def test_torchsim_init_options_validation_and_runner_kwargs() -> None:
    """Validate optimizer kwargs flattening, dtype coercion, runner_kwargs, and unknown kind."""
    import enum

    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    custom_batcher = object()
    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        dtype="float64",  # type: ignore[arg-type]
        model=_StubModel(),
        optimizer_name="fire",
        optimizer_kwargs={"dt_max": 0.1},
        max_steps=100,
        runner_kwargs={"autobatcher": custom_batcher, "max_steps": 42},
    )
    assert relaxer.optimizer == ts.Optimizer.fire
    assert isinstance(relaxer.optimizer, enum.Enum)
    assert relaxer.dtype == torch.float64
    assert relaxer._runner_kwargs.get("dt_max") == pytest.approx(0.1)
    assert relaxer._runner_kwargs["autobatcher"] is custom_batcher
    assert relaxer._optimize_batcher is None
    assert "optimizer_kwargs" not in relaxer._runner_kwargs
    assert "step_kwargs" not in relaxer._runner_kwargs
    assert "max_steps" not in relaxer._runner_kwargs
    assert relaxer.max_steps == 42

    relaxer32 = TorchSimBatchRelaxer(
        device="cpu",
        dtype="float32",  # type: ignore[arg-type]
        model=_StubModel(),
    )
    assert relaxer32.dtype == torch.float32

    with pytest.raises(SCGOValidationError, match="Unknown model_kind"):
        TorchSimBatchRelaxer(device="cpu", model_kind="bogus")
    with pytest.raises(SCGOValidationError, match="omol"):
        TorchSimBatchRelaxer(
            device="cpu",
            model_kind="fairchem",
            fairchem_model_name="uma-s-1p2p1-ft-d4rev",
            fairchem_task_name="oc25",
        )


@pytest.mark.parametrize("autobatcher", [None, True])
def test_torchsim_autobatcher_disabled_on_cpu(autobatcher: bool | None) -> None:
    """On CPU both ``autobatcher=None`` and ``True`` disable native batchers."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    stub = _StubModel()
    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=stub,
        autobatcher=autobatcher,
    )
    assert relaxer.dispersion_xc is None
    assert relaxer.model is stub
    assert relaxer._runner_kwargs["autobatcher"] is False
    assert relaxer._optimize_batcher is None
    assert relaxer._static_batcher is None


def test_torchsim_mps_policy_allows_mace_and_rejects_fairchem_and_upet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPS disables native CUDA batchers for MACE and is rejected for UMA/UPET."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    patch_mps_available(monkeypatch, available=True)

    relaxer = TorchSimBatchRelaxer(
        device="mps",
        model=_StubModel(),
        autobatcher=True,
    )
    assert str(relaxer.device).startswith("mps")
    assert relaxer._runner_kwargs["autobatcher"] is False
    assert relaxer._optimize_batcher is None
    assert relaxer._static_batcher is None

    for kind in ("fairchem", "upet"):
        with pytest.raises(SCGOValidationError, match="allow_mps=False"):
            TorchSimBatchRelaxer(
                device="mps",
                model=_StubModel(),
                model_kind=kind,
            )


def _make_fake_batcher_factory(captured: dict[str, Any], key: str) -> Any:
    """Return a fake batcher class that records its constructor kwargs under ``key``."""

    class _FakeAutoBatcher:
        def __init__(self, **kwargs: Any) -> None:
            captured[key] = dict(kwargs)

    return _FakeAutoBatcher


@pytest.mark.parametrize(
    ("extra_kw", "exp_cap", "exp_cutoff", "exp_padding", "exp_scales"),
    [
        (
            {"expected_max_atoms": 256, "max_memory_padding": 1.05},
            256,
            6.0,
            1.05,
            "n_atoms_x_density",
        ),
        (
            {"expected_max_atoms": 256, "memory_scales_with": "n_edges", "cutoff": 4.0},
            256,
            4.0,
            1.0,
            "n_edges",
        ),
        (
            {"expected_max_atoms": 10_000, "max_atoms_to_try": 128},
            128,
            6.0,
            1.0,
            "n_atoms_x_density",
        ),
        ({}, 500_000, 6.0, 1.0, "n_atoms_x_density"),
    ],
)
def test_torchsim_native_batchers_built_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
    extra_kw: dict[str, Any],
    exp_cap: int,
    exp_cutoff: float,
    exp_padding: float,
    exp_scales: str,
) -> None:
    """On GPU InFlight and Binning batchers receive probe cap, cutoff, and padding."""
    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        ts, "InFlightAutoBatcher", _make_fake_batcher_factory(captured, "inflight")
    )
    monkeypatch.setattr(
        ts, "BinningAutoBatcher", _make_fake_batcher_factory(captured, "binning")
    )

    stub_model = _StubModel()
    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        model=stub_model,
        autobatcher=None,
        **extra_kw,
    )
    assert relaxer._runner_kwargs["autobatcher"] is relaxer._optimize_batcher
    assert relaxer._static_batcher is not None
    assert relaxer.target_vram_fraction == pytest.approx(0.70)
    for key in ("inflight", "binning"):
        cfg = captured[key]
        assert cfg["model"] is stub_model
        assert cfg["memory_scales_with"] == exp_scales
        assert cfg["max_atoms_to_try"] == exp_cap
        assert cfg["max_memory_padding"] == pytest.approx(exp_padding)
        assert cfg["max_memory_scaler"] is None
        assert cfg["cutoff"] == pytest.approx(exp_cutoff)


def test_torchsim_vram_calibrator_scales_to_datacenter_vram_and_backs_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct live-model VRAM calibrator targets 95% free VRAM and steps down on OOM."""
    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="target_vram_fraction"):
        TorchSimBatchRelaxer(
            device="cpu",
            model=_StubModel(),
            target_vram_fraction=1.2,
        )

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        target_vram_fraction=0.95,
    )
    # Workload probe cap aligns unpinned relaxers without overriding explicit caps.
    relaxer.ensure_workload_probe_cap(12_000)
    assert relaxer._autobatcher_probe_cap() == 12_000
    relaxer.ensure_workload_probe_cap(4_000)
    assert relaxer._autobatcher_probe_cap() == 12_000

    # Simulate live CUDA VRAM calibration across 16 GiB workstation vs 80 GiB H100.
    gib = 1024**3
    sim_state = {"free_bytes": 16 * gib, "peak_bytes": 0, "oom_above_atoms": 10**9}

    def _fake_model(st: Any) -> dict[str, Any]:
        # 500 MiB fixed workspace + 500 MiB per 100-atom system.
        sim_state["peak_bytes"] = int(0.5 * gib + (st.n_atoms / 100.0) * 0.5 * gib)
        if st.n_atoms > sim_state["oom_above_atoms"]:
            raise RuntimeError("CUDA out of memory")
        return {
            "energy": torch.zeros(st.n_systems),
            "forces": torch.zeros((st.n_atoms, 3)),
        }

    patch_fake_cuda_vram(
        monkeypatch,
        sim_state,
        free_bytes_fn=lambda *_a, **_k: (
            sim_state["free_bytes"],
            sim_state["free_bytes"],
        ),
    )

    from scgo.calculators.torchsim_autobatch import calibrate_vram_with_meta

    systems = [
        Atoms("Cu100", positions=[[float(i), 0.0, 0.0] for i in range(100)])
        for _ in range(200)
    ]
    cal_kw: dict[str, Any] = {
        "probe_cap": 500_000,
        "memory_scales_with": "n_atoms",
        "cutoff": 6.0,
        "max_memory_padding": relaxer.max_memory_padding,
        "target_vram_fraction": relaxer.target_vram_fraction,
    }
    scaler_16g = calibrate_vram_with_meta(
        relaxer._ts, relaxer.device, relaxer.dtype, systems, _fake_model, **cal_kw
    )[0]
    sim_state["free_bytes"] = 80 * gib
    scaler_80g = calibrate_vram_with_meta(
        relaxer._ts, relaxer.device, relaxer.dtype, systems, _fake_model, **cal_kw
    )[0]
    assert scaler_16g is not None and scaler_80g is not None
    # 16 GiB * 0.95 = 15.2 GiB -> 1 + floor((15.2 - 1.0) / 0.5) = 29 systems (2,900 atoms)
    # 80 GiB * 0.95 = 76.0 GiB -> 1 + floor((76.0 - 1.0) / 0.5) = 151 systems (15,100 atoms)
    assert scaler_16g == pytest.approx(2_900.0)
    assert scaler_80g == pytest.approx(15_100.0)
    assert scaler_80g > 4.5 * scaler_16g

    # Verification OOM step-down backs off smoothly by 0.80x (OOM_SCALER_BACKOFF_FACTOR).
    sim_state["oom_above_atoms"] = 13_000
    scaler_backed_off = calibrate_vram_with_meta(
        relaxer._ts, relaxer.device, relaxer.dtype, systems, _fake_model, **cal_kw
    )[0]
    assert scaler_backed_off == pytest.approx(12_000.0)

    # Exhausted verification OOM retries keep b_accepted at b_verified (200 atoms).
    sim_state["oom_above_atoms"] = 200
    assert calibrate_vram_with_meta(
        relaxer._ts, relaxer.device, relaxer.dtype, systems, _fake_model, **cal_kw
    )[0] == pytest.approx(200.0)

    # Runtime scaler backoff steps down active batchers by 0.82x.
    relaxer._optimize_batcher = FakeAutoBatcher(10_000.0)  # type: ignore[assignment]
    relaxer._neb_vram_state.max_memory_scaler = 5_000.0
    assert relaxer._backoff_batcher_scalers(0.82) is True
    assert relaxer._optimize_batcher.max_memory_scaler == pytest.approx(8_200.0)
    assert relaxer._neb_vram_state.max_memory_scaler == pytest.approx(4_100.0)


@pytest.mark.parametrize(
    ("device", "with_static_batcher"),
    [("cuda", True), ("cpu", False), ("cuda", False)],
)
def test_relax_batch_steps_zero_routes_to_static(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    with_static_batcher: bool,
) -> None:
    """``steps=0`` uses ``ts.static`` (never ``optimize``) and routes ``_static_batcher``."""
    import numpy as np
    from ase import Atoms

    fake_binning = object() if with_static_batcher else None
    relaxer = make_bare_relaxer(
        device=device,
        _runner_kwargs={"max_steps": 100},
        _static_batcher=fake_binning,
    )
    captured: dict[str, Any] = {}
    calls = {"static": 0, "optimize": 0}
    _patch_bare_relaxer_env(
        monkeypatch,
        relaxer,
        _FakeTS(
            captured=captured,
            calls=calls,
            forbid_optimize=True,
            assert_no_optimizer=True,
        ),
    )

    results = relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=0)
    assert calls == {"static": 1, "optimize": 0}
    assert captured["autobatcher"] is (fake_binning if with_static_batcher else False)
    assert len(results) == 1
    energy, out = results[0]
    assert energy == pytest.approx(1.5)
    assert np.allclose(out.get_positions(), [[0.0, 0.0, 0.0]])
    assert "forces" in out.arrays
    assert relaxer.last_batch_relax_steps == [0]


def test_build_torchsim_relaxer_uma_sets_fairchem_and_nitro_warning_policy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """UMA factory sets fairchem kwargs without mutating _inner and suppresses only Nitro reload warnings."""
    import logging
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer

    shared_model = object()
    original_inner = object()
    calc = SimpleNamespace(
        name="UMA-uma-s-1p2",
        model_name="uma-s-1p2",
        task_name="oc25",
        device="cpu",
        _inner=original_inner,
    )
    captured: dict[str, Any] = {}

    def _fake_relaxer(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock(**kwargs)

    with (
        patch("scgo.utils.torchsim_policy.is_uma_like_calculator", return_value=True),
        patch(
            "scgo.calculators.uma_helpers.try_extract_torchsim_model_from_uma_calculator",
            return_value=shared_model,
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            side_effect=_fake_relaxer,
        ),
    ):
        build_torchsim_relaxer(calc, fmax=0.05, max_steps=50, expected_max_atoms=100)

    assert captured["model_kind"] == "fairchem"
    assert captured["fairchem_model_name"] == "uma-s-1p2"
    assert captured["fairchem_task_name"] == "oc25"
    assert captured["model"] is shared_model
    assert captured["device"] == "cpu"
    assert captured["force_tol"] == 0.05
    assert captured["max_steps"] == 50
    assert calc._inner is original_inner

    with (
        patch("scgo.utils.torchsim_policy.is_uma_like_calculator", return_value=True),
        patch(
            "scgo.calculators.uma_helpers.try_extract_torchsim_model_from_uma_calculator",
            return_value=None,
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            side_effect=lambda **kw: MagicMock(**kw),
        ),
        caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"),
    ):
        for settings, expect_warn in (
            ("default", False),
            (SimpleNamespace(merge_mole=True), False),
            ("batch", True),
        ):
            caplog.clear()
            build_torchsim_relaxer(
                SimpleNamespace(
                    model_name="uma-s-1p2",
                    task_name="oc25",
                    device="cpu",
                    inference_settings=settings,
                ),
                fmax=0.05,
                max_steps=10,
                expected_max_atoms=32,
            )
            assert (
                "Could not extract live FairChem predictor" in caplog.text
            ) is expect_warn


def test_build_torchsim_relaxer_mace_preserves_dispersion_and_device() -> None:
    """Raw MACECalculator disables r2scan-D3 by default; SCGO MACE and overrides propagate."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer

    captured: dict[str, Any] = {}

    def _fake_relaxer(**kwargs: Any) -> Any:
        captured.clear()
        captured.update(kwargs)
        return MagicMock(**kwargs)

    with (
        patch("scgo.utils.torchsim_policy.is_uma_like_calculator", return_value=False),
        patch("scgo.utils.torchsim_policy.is_upet_like_calculator", return_value=False),
        patch("scgo.utils.torchsim_policy.is_mace_like_calculator", return_value=True),
        patch(
            "scgo.calculators.mace_helpers.try_extract_torchsim_model_from_mace_calculator",
            return_value=None,
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            side_effect=_fake_relaxer,
        ),
    ):
        # Raw MACECalculator has no dispersion_xc attribute -> defaults to None (no silent D3).
        build_torchsim_relaxer(
            SimpleNamespace(model_name="mace_matpes_0", device="cpu"),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
        )
        assert captured["device"] == "cpu"
        assert captured["dispersion_xc"] is None

        # Explicit torchsim_params override still enables dispersion_xc="r2scan".
        build_torchsim_relaxer(
            SimpleNamespace(model_name="mace_matpes_0", device="cpu"),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
            torchsim_params={"dispersion_xc": "r2scan"},
        )
        assert captured["dispersion_xc"] == "r2scan"

        # SCGO MACE wrapper with dispersion_xc="r2scan" propagates "r2scan".
        build_torchsim_relaxer(
            SimpleNamespace(
                model_name="mace_matpes_0", device="cpu", dispersion_xc="r2scan"
            ),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
        )
        assert captured["dispersion_xc"] == "r2scan"

        # SCGO MACE with explicit dispersion_xc=None propagates None.
        build_torchsim_relaxer(
            SimpleNamespace(
                model_name="mace_matpes_0", device="cpu", dispersion_xc=None
            ),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
        )
        assert captured["dispersion_xc"] is None

        # Raw MACECalculator lacking model_name works via torchsim_params["mace_model_name"].
        build_torchsim_relaxer(
            SimpleNamespace(device="cpu"),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
            torchsim_params={"mace_model_name": "mace_mp_small"},
        )
        assert captured["mace_model_name"] == "mace_mp_small"
        assert captured["dispersion_xc"] is None

    # Raw MACECalculator lacking model_name also succeeds when live module is extracted.
    live_mod = object()
    with (
        patch("scgo.utils.torchsim_policy.is_uma_like_calculator", return_value=False),
        patch("scgo.utils.torchsim_policy.is_upet_like_calculator", return_value=False),
        patch("scgo.utils.torchsim_policy.is_mace_like_calculator", return_value=True),
        patch(
            "scgo.calculators.mace_helpers.try_extract_torchsim_model_from_mace_calculator",
            return_value=live_mod,
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            side_effect=_fake_relaxer,
        ),
    ):
        build_torchsim_relaxer(
            SimpleNamespace(device="cpu"),
            fmax=0.05,
            max_steps=20,
            expected_max_atoms=50,
        )
        assert captured["model"] is live_mod
        assert captured["mace_model_name"] is None
        assert captured["dispersion_xc"] is None

    from ase.calculators.emt import EMT

    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="does not support TorchSim"):
        build_torchsim_relaxer(EMT(), fmax=0.05, max_steps=5, expected_max_atoms=4)


def test_validate_torchsim_params_accepts_known_and_rejects_unknown_keys() -> None:
    """Unknown ``torchsim_params`` keys fail fast; valid/None/empty pass."""
    from scgo.calculators.torchsim_helpers import _validate_torchsim_params
    from scgo.exceptions import SCGOConfigurationError

    assert _validate_torchsim_params(None) == {}
    assert _validate_torchsim_params({}) == {}
    with pytest.raises(SCGOConfigurationError, match="Unknown torchsim_params key"):
        _validate_torchsim_params(
            {
                "force_tol": 0.1,
                "expected_max_atoms": 100,
                "probe_atoms": object(),
                "geometry_tag": "neb-surface_cluster",
            }
        )
    valid = _validate_torchsim_params({"force_tol": 0.1, "expected_max_atoms": 100})
    assert valid == {"force_tol": pytest.approx(0.1), "expected_max_atoms": 100}


@pytest.mark.requires_mace
def test_ensure_torchsim_mace_wrapper_does_not_upcast_shared_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapping must not cast the live ASE calculator's weights in place."""
    import torch
    import torch_sim.models.mace as ts_mace

    from scgo.calculators.torchsim_models import ensure_torchsim_mace_wrapper

    fake_cls = _make_fake_mace_model_cls(cast_in_place=True)
    monkeypatch.setattr(ts_mace, "MaceModel", fake_cls)

    source = _make_fake_mace_module()
    assert next(source.parameters()).dtype == torch.float32

    wrapper = ensure_torchsim_mace_wrapper(source, torch.device("cpu"), torch.float64)

    assert isinstance(wrapper, fake_cls)
    assert next(wrapper.model.parameters()).dtype == torch.float64
    # The shared ASE calculator module must keep its own precision.
    assert next(source.parameters()).dtype == torch.float32
    assert wrapper.model is not source


@pytest.mark.requires_mace
def test_ensure_torchsim_mace_wrapper_falls_back_when_deepcopy_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Uncopyable module returns None on dtype mismatch, and shares live module when dtypes match."""
    import copy

    import torch
    import torch_sim.models.mace as ts_mace

    from scgo.calculators.torchsim_models import ensure_torchsim_mace_wrapper

    fake_cls = _make_fake_mace_model_cls(cast_in_place=False)
    monkeypatch.setattr(ts_mace, "MaceModel", fake_cls)

    def _boom(_obj: Any, _memo: Any = None) -> Any:
        raise TypeError("cannot deepcopy this module")

    monkeypatch.setattr(copy, "deepcopy", _boom)

    source = _make_fake_mace_module()
    assert next(source.parameters()).dtype == torch.float32

    # Dtype mismatch (float64 requested vs float32 live): refuse in-place upcast -> None.
    with caplog.at_level("WARNING", logger="scgo.calculators.torchsim_models"):
        wrapper_mismatch: Any = ensure_torchsim_mace_wrapper(
            source, torch.device("cpu"), torch.float64
        )
    assert wrapper_mismatch is None
    assert next(source.parameters()).dtype == torch.float32
    assert any("deep-copy" in rec.message for rec in caplog.records)

    # Matching dtype (float32 requested == float32 live): share live module safely.
    caplog.clear()
    with caplog.at_level("WARNING", logger="scgo.calculators.torchsim_models"):
        wrapper_match: Any = ensure_torchsim_mace_wrapper(
            source, torch.device("cpu"), torch.float32
        )
    assert isinstance(wrapper_match, fake_cls)
    assert wrapper_match.model is source
    assert any("deep-copy" in rec.message for rec in caplog.records)


def _make_fake_mace_module() -> Any:
    """A tiny ``nn.Module`` whose class name triggers the MACE wrapper branch."""
    import torch

    class ScaleShiftMACE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    return ScaleShiftMACE().to(dtype=torch.float32)


def test_relaxer_call_time_max_steps_sbs_clamping_and_scalar_energy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Call-time ``max_steps``, ``steps_between_swaps`` clamping, and 0-D scalar energy work cleanly."""
    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        max_steps=3,
        force_tol=None,
    )
    assert "max_steps" not in relaxer._runner_kwargs

    captured: list[dict[str, Any]] = []

    def _capture(kw: dict[str, Any]) -> _FakeState:
        captured.append(kw)
        return _FakeState(torch.tensor(-3.25))

    _patch_bare_relaxer_env(monkeypatch, relaxer, _FakeTS(on_optimize=_capture))

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    out = relaxer.relax_batch([atoms])
    assert out[0][0] == pytest.approx(-3.25)
    assert captured[-1]["max_steps"] == 3

    relaxer.max_steps = 7
    relaxer.relax_batch([atoms])
    assert captured[-1]["max_steps"] == 7
    assert captured[-1]["steps_between_swaps"] == 1

    relaxer.relax_batch([atoms], steps=10)
    assert captured[-1]["max_steps"] == 10
    assert "steps_between_swaps" not in captured[-1]

    relaxer.relax_batch([atoms], steps=2)
    assert captured[-1]["max_steps"] == 2


def test_relax_batch_preserves_tags_constraints_and_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optimize path returns the same metadata as the static path."""
    import numpy as np
    import torch
    from ase import Atoms
    from ase.constraints import FixAtoms

    def _make_input(shift: float) -> Atoms:
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 + shift]])
        atoms.set_tags([0, 1])
        atoms.set_constraint(FixAtoms(indices=[0]))
        atoms.info["key_value_pairs"] = {"gaid": 11}
        atoms.info["confid"] = 3
        return atoms

    inputs = [_make_input(0.0), _make_input(0.1)]

    relaxer = make_bare_relaxer(device="cpu", max_steps=1)
    # ``SimState.to_atoms`` returns bare Atoms: no tags, no constraints, no info.
    bare_out = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]]) for _ in range(2)
    ]
    _patch_bare_relaxer_env(
        monkeypatch,
        relaxer,
        _FakeTS(
            on_optimize=lambda _kw: _FakeState(
                torch.tensor([-1.0, -2.0]),
                atoms=bare_out,
                forces=torch.zeros((4, 3)),
            )
        ),
    )

    results = relaxer.relax_batch(inputs, steps=1)
    assert len(results) == 2

    for src, (_energy, out) in zip(inputs, results, strict=True):
        assert np.array_equal(out.get_tags(), src.get_tags())
        assert len(out.constraints) == 1
        assert isinstance(out.constraints[0], FixAtoms)
        assert list(out.constraints[0].index) == [0]
        assert out.constraints[0] is not src.constraints[0]
        assert out.info["confid"] == 3
        assert out.info["key_value_pairs"]["gaid"] == 11
        # The input must not be aliased by the tag writes.
        assert "raw_score" not in src.info["key_value_pairs"]

    # Mutating the output tags must not touch the input.
    _energy, first_out = results[0]
    first_out.set_tags([5, 5])
    assert np.array_equal(inputs[0].get_tags(), [0, 1])


@pytest.mark.parametrize("steps", [10, 0])
def test_relax_batch_retries_on_max_metric_sticky_scaler(
    monkeypatch: pytest.MonkeyPatch,
    steps: int,
) -> None:
    """Both ``ts.optimize`` and ``ts.static`` re-probe once on a sticky max_metric ValueError."""
    import torch
    from ase import Atoms

    relaxer = make_bare_relaxer(
        device="cpu",
        _runner_kwargs={"max_steps": 100},
    )
    calls = {"count": 0}
    max_metric_err = (
        "Max metric of system with index 0 in states: 914.0 is greater "
        "than max_metric 605.0, please set a larger max_metric"
    )

    def _fail_once_opt(_kw: dict[str, Any]) -> _FakeState:
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError(max_metric_err)
        return _FakeState(energy=1.0)

    def _fail_once_static(kw: dict[str, Any]) -> list[dict[str, Any]]:
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError(max_metric_err)
        n = len(kw["system"]) if isinstance(kw["system"], list) else 1
        return [
            {"potential_energy": torch.tensor([1.5]), "forces": torch.zeros((1, 3))}
            for _ in range(n)
        ]

    relaxer._optimize_batcher = FakeAutoBatcher(605.0)
    relaxer._static_batcher = FakeAutoBatcher(605.0)
    _patch_bare_relaxer_env(
        monkeypatch,
        relaxer,
        _FakeTS(on_optimize=_fail_once_opt, on_static=_fail_once_static),
    )

    releases = patch_release_gpu_memory(
        monkeypatch, "scgo.calculators.torchsim_helpers.release_gpu_memory"
    )
    oom_seen: list[BaseException] = []

    def _record_oom(exc: BaseException) -> bool:
        oom_seen.append(exc)
        return False

    monkeypatch.setattr(
        "scgo.calculators.torchsim_autobatch.is_cuda_oom_error", _record_oom
    )

    results = relaxer.relax_batch(
        [Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=steps
    )
    assert calls["count"] == 2
    assert len(results) == 1
    assert len(releases) == 1
    assert oom_seen == []
    assert relaxer._optimize_batcher.max_memory_scaler is None
    assert relaxer._static_batcher.max_memory_scaler is None
    assert relaxer.max_memory_scaler is None


def _make_lj_relaxer(
    max_steps: int = 10, force_tol: float = 0.05, *, model_kind: str = "mace"
) -> Any:
    """CPU TorchSim relaxer backed by the built-in LennardJonesModel (no weights)."""
    import torch
    from torch_sim.models.lennard_jones import LennardJonesModel

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=8.5,
        device=torch.device("cpu"),
        compute_forces=True,
        compute_stress=False,
    )
    return TorchSimBatchRelaxer(
        model=model,
        model_kind=model_kind,
        device=torch.device("cpu"),
        force_tol=force_tol,
        max_steps=max_steps,
    )


def test_torchsim_fixbondlengths_preserved_in_batch() -> None:
    """FixBondLengths, FixAtoms, combined constraints, and UPET 2D slabs survive relaxation."""
    import numpy as np
    from ase import Atoms
    from ase.constraints import FixAtoms, FixBondLengths

    from scgo.metadata.atoms import get_tag

    relaxer = _make_lj_relaxer(max_steps=10)

    # s0: FixBondLengths alone; s1: FixAtoms alone; s2: combined FixAtoms + FixBondLengths.
    s0 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.3]], cell=[20, 20, 20])
    s0.set_constraint(FixBondLengths([(0, 1)]))
    s1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], cell=[20, 20, 20])
    s1.set_constraint(FixAtoms(indices=[0]))
    s2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]], cell=[20, 20, 20])
    s2.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(0, 1)])])

    results = relaxer.relax_batch([s0, s1, s2])
    assert len(results) == 3
    (_e0, r0), (_e1, r1), (_e2, r2) = results

    assert r0.get_distance(0, 1) == pytest.approx(1.3, abs=1e-5)
    assert np.allclose(r1.positions[0], [0.0, 0.0, 0.0], atol=1e-6)
    assert 1.5 < r1.get_distance(0, 1) < 4.0
    assert np.allclose(r2.positions[0], [0.0, 0.0, 0.0], atol=1e-10)
    assert r2.get_distance(0, 1) == pytest.approx(1.5, abs=1e-5)

    assert len(relaxer.last_batch_relax_steps) == 3
    assert all(s > 0 for s in relaxer.last_batch_relax_steps)
    assert len(relaxer.last_batch_converged) == 3
    assert get_tag(r0, "relaxation_steps") == relaxer.last_batch_relax_steps[0]
    assert get_tag(r0, "final_fmax") is not None
    assert isinstance(get_tag(r0, "relax_converged"), bool)

    # UPET 2D slab (zeroed vacuum during neighbor prep) restores cell/PBC and bond length.
    upet_relaxer = _make_lj_relaxer(max_steps=10, model_kind="upet")
    slab = Atoms(
        "OH",
        positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.96]],
        cell=[10.0, 10.0, 20.0],
        pbc=(True, True, False),
    )
    slab.set_constraint(FixBondLengths([(0, 1)]))
    _e_slab, r_slab = upet_relaxer.relax_batch([slab])[0]
    assert r_slab.get_distance(0, 1, mic=True) == pytest.approx(0.96, abs=1e-5)
    assert list(r_slab.pbc) == [True, True, False]
    assert r_slab.cell[2, 2] == pytest.approx(20.0)


def test_torchsim_max_steps_none_raises_and_bfgs_per_system_steps() -> None:
    """``max_steps=None`` raises on direct ``relax_batch``; BFGS/LBFGS tensor steps work."""
    from types import SimpleNamespace

    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import _per_system_steps_from_optimize_state
    from scgo.exceptions import SCGOValidationError

    relaxer = _make_lj_relaxer(max_steps=1)
    relaxer.max_steps = None
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.5]], cell=[20, 20, 20])
    with pytest.raises(SCGOValidationError, match="max_steps is None"):
        relaxer.relax_batch([h2])
    with pytest.raises(SCGOValidationError, match="max_steps >= 0"):
        relaxer.relax_batch([h2], steps=-1)

    fake_bfgs = SimpleNamespace(n_iter=torch.tensor([3, 7], dtype=torch.int32))
    assert _per_system_steps_from_optimize_state(fake_bfgs, 2) == [3, 7]


def test_relax_batch_fixatoms_with_autograd_forces() -> None:
    """Conservative autograd forces (detached per ModelInterface 0.7.0) + FixAtoms work cleanly."""
    import math

    import numpy as np
    import torch_sim as ts
    from ase import Atoms
    from ase.constraints import FixAtoms
    from torch_sim.models.interface import _check_output_detached

    torch = pytest.importorskip("torch")
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    def _autograd_forward(self: Any, state: Any, **_kwargs: Any) -> dict[str, Any]:
        pos = state.positions.detach().to(dtype=self._dtype).requires_grad_(True)
        # Minimum at (1.5, 1.5, 1.5) so atom 0 at (0, 0, 0) feels a strong force.
        per_atom = (pos - 1.5).pow(2).sum(dim=-1)
        energy = torch.zeros(state.n_systems, device=pos.device, dtype=pos.dtype)
        energy = energy.index_add(0, state.system_idx, per_atom)
        (forces,) = torch.autograd.grad(energy.sum(), pos)
        return {"energy": energy.detach(), "forces": (-forces).detach()}

    def _h2(z_extra: float) -> Atoms:
        atoms = Atoms(
            "H2",
            positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 + z_extra]],
            cell=[10.0, 10.0, 10.0],
        )
        atoms.set_constraint(FixAtoms(indices=[0]))
        return atoms

    model = make_dummy_torchsim_model(
        dtype=torch.float64,
        cls_name="AutogradForcesModel",
        extra_attrs={"_memory_scales_with": "n_atoms"},
        forward_fn=_autograd_forward,
    )
    inputs = [_h2(0.0), _h2(0.3)]
    _check_output_detached(
        model.forward(ts.initialize_state(inputs, torch.device("cpu"), torch.float64)),
        model,
    )
    relaxer = TorchSimBatchRelaxer(
        model=model,
        device="cpu",
        dtype=torch.float64,
        force_tol=0.01,
        max_steps=3,
        autobatcher=False,
    )
    results = relaxer.relax_batch(inputs, steps=3)
    assert len(results) == 2
    for src, (energy, atoms) in zip(inputs, results, strict=True):
        assert math.isfinite(energy) and energy >= 0.0
        assert len(atoms) == 2
        assert np.allclose(atoms.positions[0], [0.0, 0.0, 0.0], atol=1e-12)
        assert float(np.linalg.norm(atoms.positions[1] - src.positions[1])) > 1e-3


def test_autobatcher_memory_estimation_prints_suppressed_with_summary(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Suppress torch-sim memory prints; one INFO summary per kind, re-announce after reset."""
    import torch
    from ase import Atoms

    from scgo.utils.logging import configure_logging

    configure_logging(1)
    relaxer = make_bare_relaxer(
        device="cuda",
        max_atoms_to_try=256,
        expected_max_atoms=256,
        max_steps=10,
        _runner_kwargs={"max_steps": 10},
    )

    def _opt_print(_kw: dict[str, Any]) -> _FakeState:
        print("Model Memory Estimation: Running forward pass on state with 1 atoms.")
        relaxer._optimize_batcher.max_memory_scaler = 42.5
        return _FakeState(energy=1.0)

    def _static_print(_kw: dict[str, Any]) -> list[dict[str, Any]]:
        print("Model Memory Estimation: Running forward pass on state with 1 atoms.")
        relaxer._static_batcher.max_memory_scaler = 18.0
        return [
            {"potential_energy": torch.tensor([1.5]), "forces": torch.zeros((1, 3))}
        ]

    relaxer._optimize_batcher = FakeAutoBatcher(None)
    relaxer._static_batcher = FakeAutoBatcher(None)
    _patch_bare_relaxer_env(
        monkeypatch,
        relaxer,
        _FakeTS(on_optimize=_opt_print, on_static=_static_print),
    )
    patch_release_gpu_memory(
        monkeypatch, "scgo.calculators.torchsim_helpers.release_gpu_memory"
    )

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])

    relaxer.relax_batch([atoms])
    out = capfd.readouterr().out
    assert "Model Memory Estimation" not in out
    assert out.count("TorchSim autobatcher (relax)") == 1
    assert "max_memory_scaler=42.5" in out

    relaxer.relax_batch([atoms])
    out = capfd.readouterr().out
    assert "Model Memory Estimation" not in out
    assert "TorchSim autobatcher (relax)" not in out

    relaxer._reset_and_reprobe()
    relaxer.relax_batch([atoms])
    assert capfd.readouterr().out.count("TorchSim autobatcher (relax)") == 1

    relaxer.relax_batch([atoms], steps=0)
    out = capfd.readouterr().out
    assert "Model Memory Estimation" not in out
    assert out.count("TorchSim autobatcher (single-point)") == 1


def _relaxer_with_scripted_batch(script: list[Any]) -> tuple[Any, list[int]]:
    """Build a bare relaxer whose ``_relax_batch_once`` follows ``script``."""
    relaxer = make_bare_relaxer(device="cpu")
    calls: list[int] = []

    def _once(atoms_list: list[Any], *, steps: Any) -> Any:
        _ = steps
        calls.append(len(atoms_list))
        action = script.pop(0)
        if isinstance(action, BaseException):
            raise action
        return action

    relaxer._relax_batch_once = _once
    return relaxer, calls


def test_optimize_warp_oom_retries_after_one_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Warp pool OOM from ``optimize`` releases caches once, then retries the same batch."""
    import torch
    from ase import Atoms

    from scgo.utils.cuda import is_cuda_oom_error as real_is_oom

    relaxer = make_bare_relaxer(
        device="cpu",
        max_memory_scaler=10.0,
        max_steps=10,
        _runner_kwargs={"max_steps": 10},
    )
    atoms = [
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        Atoms("H", positions=[[1.0, 0.0, 0.0]]),
    ]
    events: list[str] = []

    def _oom_once_opt(kw: dict[str, Any]) -> _FakeState:
        events.append(f"optimize:{len(kw['system'])}")
        if len(events) == 1:
            raise RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
        return _FakeState(torch.tensor([1.0, 2.0]), atoms=atoms)

    relaxer._optimize_batcher = FakeAutoBatcher(10.0)
    _patch_bare_relaxer_env(monkeypatch, relaxer, _FakeTS(on_optimize=_oom_once_opt))

    release_kwargs: list[dict[str, Any]] = []

    def _release(**kwargs: Any) -> str:
        release_kwargs.append(dict(kwargs))
        events.append("release")
        return "before -> after"

    classified: list[type[BaseException]] = []

    def _spy(exc: BaseException) -> bool:
        classified.append(type(exc))
        return real_is_oom(exc)

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory", _release
    )
    monkeypatch.setattr("scgo.calculators.torchsim_autobatch.is_cuda_oom_error", _spy)

    results = relaxer.relax_batch(atoms)
    assert [energy for energy, _atoms in results] == [1.0, 2.0]
    assert events == ["optimize:2", "release", "optimize:2"]
    assert release_kwargs and release_kwargs[0]["include_snapshot"] is True
    assert classified == [RuntimeError]
    assert relaxer._optimize_batcher.max_memory_scaler == 10.0
    assert relaxer.max_memory_scaler == 10.0


def test_relax_batch_oom_split_single_fail_and_non_oom_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase import Atoms

    from scgo.exceptions import SCGORuntimeError

    warp_oom = RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    atoms = [
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        Atoms("He", positions=[[1.0, 0.0, 0.0]]),
    ]
    relaxer, calls = _relaxer_with_scripted_batch(
        [warp_oom, warp_oom, [(1.0, atoms[0])], [(2.0, atoms[1])]]
    )
    inner_once = relaxer._relax_batch_once
    step_counts = iter([4, 7])

    def _once_with_steps(atoms_list: list[Any], *, steps: Any) -> Any:
        out = inner_once(atoms_list, steps=steps)
        relaxer.last_batch_relax_steps = [next(step_counts)] * len(atoms_list)
        return out

    relaxer._relax_batch_once = _once_with_steps
    releases = patch_release_gpu_memory(
        monkeypatch, "scgo.calculators.torchsim_helpers.release_gpu_memory"
    )

    results = relaxer.relax_batch(atoms)
    assert [energy for energy, _atoms in results] == [1.0, 2.0]
    assert calls == [2, 2, 1, 1]
    assert relaxer.last_batch_relax_steps == [4, 7]

    # Single-structure persistent OOM raises SCGORuntimeError after one retry.
    r_single, calls_s = _relaxer_with_scripted_batch([warp_oom, warp_oom])
    with pytest.raises(SCGORuntimeError, match="one structure"):
        r_single.relax_batch([atoms[0]])
    assert calls_s == [1, 1]

    # Non-OOM RuntimeError propagates immediately without retrying or releasing VRAM.
    releases.clear()
    r_err, calls_e = _relaxer_with_scripted_batch(
        [RuntimeError("neighbor list failed")]
    )
    with pytest.raises(RuntimeError, match="neighbor list failed"):
        r_err.relax_batch([atoms[0]])
    assert calls_e == [1]
    assert releases == []


def test_unconverged_max_steps_warnings_and_logs_are_suppressed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TorchSim 0.7.0 max_steps UserWarning and torch_sim.runners warning are silenced."""
    import logging
    import warnings

    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    def _steep_forward(_self: Any, state: Any, **_kwargs: Any) -> dict[str, Any]:
        pos = state.positions
        e = torch.zeros(state.n_systems, dtype=pos.dtype, device=pos.device)
        e.index_add_(0, state.system_idx, (pos**2).sum(dim=1))
        return {"energy": e, "forces": -2.0 * pos}

    relaxer = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(
            cls_name="_SteepModel", forward_fn=_steep_forward
        ),
        device="cpu",
        dtype=torch.float64,
        force_tol=1e-9,
        max_steps=1,
    )
    atoms = Atoms("H", positions=[[2.0, 0.0, 0.0]], cell=[10, 10, 10], pbc=False)
    with (
        warnings.catch_warnings(record=True) as caught,
        caplog.at_level(logging.WARNING, logger="torch_sim.runners"),
    ):
        warnings.simplefilter("always")
        relaxer.relax_batch([atoms], steps=1)

    unconverged_warns = [w for w in caught if "without converging" in str(w.message)]
    assert unconverged_warns == []
    assert "without converging" not in caplog.text


def test_relaxer_get_hessian_dispatches_across_all_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``TorchSimBatchRelaxer.get_hessian`` routes custom, Metatomic, FairChem, MACE, and fallback models."""
    from types import SimpleNamespace

    import numpy as np
    import torch
    from ase import Atoms

    import scgo.calculators.dispersion as disp_mod
    import scgo.calculators.mace_helpers as mace_mod
    import scgo.calculators.torchsim_helpers as ts_helpers
    import scgo.calculators.torchsim_models as ts_models
    import scgo.calculators.uma_helpers as uma_mod
    import scgo.calculators.upet_helpers as upet_mod
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    eye6 = np.eye(6, dtype=np.float64)

    # Unknown custom ModelInterface without get_hessian returns None (triggers FD backup)
    rel_plain = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(), device="cpu", dtype=torch.float64
    )
    assert rel_plain.get_hessian(atoms) is None

    # Custom ModelInterface with get_hessian returns its analytical matrix
    custom_with_h = make_dummy_torchsim_model(
        extra_attrs={"get_hessian": lambda _a: 2.0 * eye6}
    )
    rel_custom = TorchSimBatchRelaxer(
        model=custom_with_h, device="cpu", dtype=torch.float64
    )
    h_custom = rel_custom.get_hessian(atoms)
    assert h_custom is not None
    np.testing.assert_allclose(h_custom, 2.0 * eye6)

    # MetatomicModel routes to compute_metatomic_analytical_hessian and sets model_kind='upet'
    monkeypatch.setattr(
        upet_mod,
        "compute_metatomic_analytical_hessian",
        lambda _mm, _a: 3.0 * eye6,
    )
    rel_upet = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(cls_name="MetatomicModel"),
        device="cpu",
        dtype=torch.float64,
    )
    assert rel_upet.model_kind == "upet"
    assert rel_upet._is_model_kind("upet") is True
    assert rel_upet._is_model_kind("mace") is False
    h_upet = rel_upet.get_hessian(atoms)
    assert h_upet is not None
    np.testing.assert_allclose(h_upet, 3.0 * eye6)

    # FairChemModel routes to build/compute UMA Hessian, updates model_kind='fairchem', and defaults float64
    monkeypatch.setattr(
        uma_mod, "build_uma_hessian_calculator", lambda *_a, **_k: "fake_uma_hc"
    )
    monkeypatch.setattr(
        uma_mod,
        "compute_uma_analytical_hessian",
        lambda hc, _a, **_k: 4.0 * eye6 if hc == "fake_uma_hc" else eye6,
    )
    rel_uma = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(cls_name="FairChemModel"),
        fairchem_model_name="uma-s-1p2p1",
        fairchem_task_name="oc25",
        device="cpu",
    )
    assert rel_uma.model_kind == "fairchem"
    assert rel_uma._is_model_kind("fairchem") is True
    assert rel_uma._is_model_kind("mace") is False
    assert rel_uma.dtype == torch.float64
    h_uma = rel_uma.get_hessian(atoms)
    assert h_uma is not None
    np.testing.assert_allclose(h_uma, 4.0 * eye6)

    # SumModel unwrapping + r2SCAN-D3 Hessian addition when dispersion_xc is enabled
    from torch_sim.models.interface import SumModel

    def _make_sum_stub(sub: object) -> object:
        stub = SumModel.__new__(SumModel)
        stub.__dict__["models"] = [sub]
        stub.__dict__["device"] = getattr(sub, "device", torch.device("cpu"))
        stub.__dict__["dtype"] = getattr(sub, "dtype", torch.float64)
        return stub

    monkeypatch.setattr(
        ts_helpers,
        "wrap_model_with_r2scan_d3",
        _make_sum_stub,
    )
    monkeypatch.setattr(disp_mod, "make_r2scan_d3_model", lambda **_k: "fake_d3_model")
    monkeypatch.setattr(
        disp_mod,
        "r2scan_d3_hessian",
        lambda _a, m: 0.5 * eye6 if m == "fake_d3_model" else 0.0 * eye6,
    )
    rel_sum_d3 = TorchSimBatchRelaxer(
        model=custom_with_h,
        dispersion_xc="r2scan",
        device="cpu",
        dtype=torch.float64,
    )
    h_sum_d3 = rel_sum_d3.get_hessian(atoms)
    assert h_sum_d3 is not None
    np.testing.assert_allclose(h_sum_d3, 2.5 * eye6)

    # MaceModel routes to lazy MACE(...).get_hessian
    monkeypatch.setattr(
        mace_mod,
        "MACE",
        lambda **_k: SimpleNamespace(get_hessian=lambda _a: 5.0 * eye6),
    )
    rel_mace = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(cls_name="MaceModel"),
        model_kind="mace",
        mace_model_name="mace_matpes_0",
        device="cpu",
        dtype=torch.float64,
    )
    h_mace = rel_mace.get_hessian(atoms)
    assert h_mace is not None
    np.testing.assert_allclose(h_mace, 5.0 * eye6)

    # Default FairChem & UPET loader helpers initialize models (UPET triggers compat shim).
    events: list[str] = []
    monkeypatch.setattr(
        upet_mod,
        "ensure_metatomic_torchsim_compat",
        lambda: events.append("upet_compat"),
    )

    def _fake_fc_model(**kw: Any) -> tuple[str, dict[str, Any]]:
        events.append("fairchem_init")
        return ("fairchem_loaded", kw)

    def _fake_meta_model(atomistic: Any, **kw: Any) -> tuple[str, Any, dict[str, Any]]:
        events.append("upet_init")
        return ("upet_loaded", atomistic, kw)

    patch_module_tree(
        monkeypatch,
        {
            "torch_sim.models.fairchem": {"FairChemModel": _fake_fc_model},
            "metatomic_torchsim": {"MetatomicModel": _fake_meta_model},
            "upet": {"get_upet": lambda **kw: ("atomistic", kw)},
        },
    )
    assert (
        ts_models.load_default_fairchem_model(
            device="cpu",
            dtype=torch.float32,
            fairchem_model_name="uma-s-1p2",
            fairchem_task_name="oc25",
        )[0]
        == "fairchem_loaded"
    )
    assert (
        ts_models.load_default_upet_model(
            device="cpu",
            upet_model_name="pet-mad-s",
            upet_version="1.0.2",
        )[0]
        == "upet_loaded"
    )
    assert events == ["fairchem_init", "upet_compat", "upet_init"]


def test_sync_device_dtype_from_model_warns_on_explicit_override(
    caplog,
) -> None:
    """F11: overriding an explicit user dtype/device logs a WARNING."""
    import logging

    import torch

    class _DummyModel:
        device = torch.device("cpu")
        dtype = torch.float32

    relaxer = make_bare_relaxer(
        device="cpu",
        model=_DummyModel(),
        dtype=torch.float64,
        _explicit_dtype=True,
    )

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        relaxer._sync_device_dtype_from_model()

    assert relaxer.dtype == torch.float32
    assert any("differs from model.dtype" in r.message for r in caplog.records)


def test_finalize_torchsim_atoms_metadata_forces_and_validation() -> None:
    """_finalize_torchsim_atoms handles non-finite tags, deep info copy, SPC raw forces, and shape checks."""
    import numpy as np
    from ase import Atoms
    from ase.constraints import FixAtoms

    from scgo.calculators.torchsim_params import _finalize_torchsim_atoms
    from scgo.exceptions import SCGORuntimeError
    from scgo.metadata.atoms import get_tag, set_tags

    src = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    set_tags(src, final_fmax=0.01)
    src.info["nested"] = {"items": [1, 2]}
    src.info["list_meta"] = [10, 20]

    out = _finalize_torchsim_atoms(
        Atoms("H2", positions=src.positions.copy()),
        src,
        float("nan"),
        final_fmax=float("nan"),
        reattach_metadata=True,
    )
    assert get_tag(out, "raw_score") is None
    assert get_tag(out, "potential_energy") is None
    assert get_tag(out, "non_finite_energy") is True
    assert get_tag(out, "final_fmax") is None
    assert "final_fmax" not in out.info

    # Mutating copied nested structures must not alias source.info.
    out.info["nested"]["items"].append(3)
    out.info["list_meta"].append(30)
    assert src.info["nested"]["items"] == [1, 2]
    assert src.info["list_meta"] == [10, 20]

    # Missing final_fmax (None) also clears stale final_fmax even on finite energy.
    out_none = _finalize_torchsim_atoms(
        Atoms("H2", positions=src.positions.copy()),
        src,
        -1.5,
        final_fmax=None,
        reattach_metadata=True,
    )
    assert get_tag(out_none, "final_fmax") is None

    # Finite run attaches SPC raw forces and stores constraint-projected forces in arrays.
    src_fixed = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    src_fixed.set_constraint(FixAtoms(indices=[0]))
    raw_f = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype=float)
    out_fixed = _finalize_torchsim_atoms(
        Atoms("Pt2", positions=src_fixed.positions.copy()),
        src_fixed,
        -5.0,
        forces=raw_f,
        reattach_metadata=True,
    )
    assert out_fixed.calc is not None
    np.testing.assert_allclose(out_fixed.get_forces(apply_constraint=False), raw_f)
    np.testing.assert_allclose(out_fixed.arrays["forces"][0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out_fixed.arrays["forces"][1], [-1.0, -2.0, -3.0])

    # Non-(N, 3) force arrays must raise SCGORuntimeError.
    for bad_forces in (np.zeros((2, 2)), np.zeros((2,)), np.zeros((1, 3))):
        with pytest.raises(SCGORuntimeError, match="Forces shape mismatch"):
            _finalize_torchsim_atoms(
                Atoms("H2", positions=src.positions.copy()),
                src,
                -1.5,
                forces=bad_forces,
            )


def test_relax_batch_marks_relax_converged_false_on_non_finite_energy_or_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite energy or positions must mark relax_converged=False even with zero forces."""
    import torch
    from ase import Atoms

    from scgo.metadata.atoms import get_tag

    relaxer = make_bare_relaxer(device="cpu", force_tol=0.05, max_steps=5)
    a_nan_e = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    a_nan_pos = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    a_ok = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

    bad_pos_atoms = a_nan_pos.copy()
    bad_pos_atoms.positions[0, 0] = float("nan")
    _patch_bare_relaxer_env(
        monkeypatch,
        relaxer,
        _FakeTS(
            on_optimize=lambda _kw: _FakeState(
                torch.tensor([float("nan"), -1.0, -2.0], dtype=torch.float64),
                atoms=[a_nan_e, bad_pos_atoms, a_ok],
                forces=torch.zeros((6, 3), dtype=torch.float64),
                system_extras={},
            )
        ),
    )

    out = relaxer._relax_batch_once([a_nan_e, a_nan_pos, a_ok], steps=5)
    assert relaxer.last_batch_converged == [False, False, True]
    assert get_tag(out[0][1], "relax_converged") is False
    assert get_tag(out[0][1], "non_finite_energy") is True
    assert get_tag(out[0][1], "raw_score") is None
    assert get_tag(out[1][1], "relax_converged") is False
    assert get_tag(out[2][1], "relax_converged") is True


def test_reset_and_reprobe_evicts_extra_batcher_before_vram_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_reset_and_reprobe(extra_batcher=...)`` evicts cached states before freeing VRAM."""
    from types import SimpleNamespace

    relaxer = make_bare_relaxer(device="cpu")
    events: list[str] = []
    extra = SimpleNamespace(
        max_memory_scaler=50.0,
        _scgo_vram_clamped_groups=2,
        _scgo_min_group_scaler=10.0,
        _batched=object(),
        _first_batch=object(),
        _pending=[object()],
    )
    relaxer._neb_vram_state.vram_clamped_groups = 3

    def _release(**_kwargs: Any) -> str:
        assert (
            extra._batched is None
            and extra._first_batch is None
            and extra._pending == []
        )
        events.append("release")
        return ""

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory", _release
    )
    relaxer._reset_and_reprobe(extra_batcher=extra)
    assert events == ["release"]
    assert all(
        getattr(extra, a) is None
        for a in (
            "max_memory_scaler",
            "_scgo_vram_clamped_groups",
            "_scgo_min_group_scaler",
        )
    )
    assert relaxer._neb_vram_state.vram_clamped_groups is None


def test_neb_fire_step_keys_and_max_steps_zero_oom_scaler_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEB FIRE fallback filters invalid ``dt_min``; ``max_steps=0`` OOM backs off ``static``."""
    import torch
    import torch_sim as ts
    from ase import Atoms

    from scgo.calculators import torchsim_neb as ts_neb
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    # 1) Non-FIRE optimizer overridden to FIRE filters out invalid dt_min and keeps alpha_start/fire_flavor.
    relaxer = TorchSimBatchRelaxer(
        model=make_dummy_torchsim_model(),
        device="cpu",
        dtype=torch.float64,
        optimizer_name="lbfgs",
        optimizer_kwargs={
            "dt_max": 0.2,
            "dt_min": 1e-4,
            "alpha_start": 0.1,
            "fire_flavor": "ase_fire",
        },
    )
    captured_opt_kw: dict[str, Any] = {}

    def _spy_optimize(**kwargs: Any) -> Any:
        captured_opt_kw.update(kwargs)
        return kwargs["system"]

    monkeypatch.setattr(relaxer._ts, "optimize", _spy_optimize)
    band = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8 + 0.1 * k]])
        for k in range(3)
    ]
    _, state, _, band_atoms = ts_neb.build_grouped_neb_state(relaxer, [band])
    ts_neb.run_neb_stage(
        relaxer,
        state,
        n_bands=1,
        band_atoms=band_atoms,
        fmax=0.05,
        stage_max_steps=1,
        spring_constant=0.1,
        climb=False,
        band_caps=None,
        max_concurrent_bands=None,
        max_batch_atoms=None,
    )
    assert captured_opt_kw["optimizer"] == ts.Optimizer.fire
    assert "dt_min" not in captured_opt_kw
    assert captured_opt_kw["alpha_start"] == pytest.approx(0.1)
    assert captured_opt_kw["fire_flavor"] == "ase_fire"

    # 2) relax_neb_subset_recovering routes max_steps=0 OOM recovery to scaler_kind="static".
    seen_kinds: list[str] = []

    def _spy_backoff(_factor: float, *, kind: str = "all") -> bool:
        seen_kinds.append(kind)
        return False

    def _record_recovering(_items: Any, **kw: Any) -> list[Any]:
        kw["backoff_scalers"](0.8)
        return []

    monkeypatch.setattr(relaxer, "_backoff_batcher_scalers", _spy_backoff)
    monkeypatch.setattr(ts_neb, "run_items_recovering_oom", _record_recovering)
    for steps_val in (0, 5):
        ts_neb.relax_neb_subset_recovering(
            relaxer,
            [band],
            fmax=0.05,
            max_steps=steps_val,
            spring_constant=0.1,
            climb=False,
            two_stage=False,
            max_concurrent_bands=None,
            max_batch_atoms=None,
        )
    assert seen_kinds == ["static", "neb"]


def test_compute_relaxer_analytical_hessian_handles_mace_deepcopy_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncopyable live float32 MACE module falls back cleanly (returns None) instead of raising."""
    import copy

    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.calculators.torchsim_models import compute_relaxer_analytical_hessian

    mace_stub = make_dummy_torchsim_model(
        dtype=torch.float32,
        cls_name="MaceModel",
        extra_attrs={"model": torch.nn.Linear(2, 2).to(dtype=torch.float32)},
    )
    patch_module_tree(monkeypatch, {"mace.calculators": {"MACECalculator": object}})
    real_deepcopy = copy.deepcopy

    def _fail_module_deepcopy(obj: Any, memo: Any = None) -> Any:
        if isinstance(obj, torch.nn.Module):
            raise TypeError("no deepcopy")
        return real_deepcopy(obj, memo)

    monkeypatch.setattr(copy, "deepcopy", _fail_module_deepcopy)

    relaxer = TorchSimBatchRelaxer(model=mace_stub, device="cpu", dtype=torch.float32)
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    assert compute_relaxer_analytical_hessian(relaxer, atoms) is None


def test_single_point_batch_tolerates_unsupported_ase_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_single_point_batch`` skips constraint translation so unsupported ASE constraints do not raise."""
    from ase import Atoms
    from ase.constraints import FixCartesian

    relaxer = make_bare_relaxer(device="cpu", _static_batcher=None)
    calls = {"static": 0, "optimize": 0}
    relaxer._ts = _FakeTS(calls=calls, forbid_optimize=True)

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    atoms.set_constraint(FixCartesian([0], mask=(True, True, True)))
    out = relaxer._single_point_batch([atoms])
    assert calls["static"] == 1
    assert len(out) == 1
    assert out[0][0] == pytest.approx(1.5)


def test_mace_committee_calculator_raises_and_detected() -> None:
    """Multi-model MACE committee must not silently reduce to member 0."""
    from types import SimpleNamespace

    from scgo.calculators.mace_helpers import (
        is_mace_committee_calculator,
        try_extract_torchsim_model_from_mace_calculator,
    )
    from scgo.exceptions import SCGOValidationError

    single = SimpleNamespace(models=[object()])
    committee = SimpleNamespace(models=[object(), object()])
    assert is_mace_committee_calculator(single) is False  # type: ignore[arg-type]
    assert is_mace_committee_calculator(committee) is True  # type: ignore[arg-type]
    assert (
        try_extract_torchsim_model_from_mace_calculator(single) is single.models[0]  # type: ignore[arg-type]
    )
    with pytest.raises(SCGOValidationError, match="2-model committee"):
        try_extract_torchsim_model_from_mace_calculator(committee)  # type: ignore[arg-type]


def test_walk_sum_model_ignores_non_sum_model_containers() -> None:
    """_walk_sum_model must only unwrap exact torch_sim SumModel instances."""
    from scgo.calculators.torchsim_models import unwrap_torchsim_base_model

    class _FakeSerialContainer:
        def __init__(self, models: list[object]) -> None:
            self.models = models

    inner = object()
    wrapper = _FakeSerialContainer([inner, object()])
    assert unwrap_torchsim_base_model(wrapper) is wrapper


def test_autobatch_oom_bisection_warning_filters_and_mace_reload_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Cover step_down_scaler, run_items_recovering_oom, warning filter idempotence, and MACE reload warning."""
    import logging

    from scgo.calculators import torchsim_autobatch as ab
    from scgo.calculators import torchsim_helpers as tsh
    from scgo.utils import torchsim_policy as tsp

    assert ab.step_down_scaler(100.0, 10.0, 0.5) == pytest.approx(50.0)
    assert ab.step_down_scaler(15.0, 10.0, 0.5) == pytest.approx(
        10.0 * ab.OOM_SCALER_FLOOR_CLAMP_RATIO
    )
    assert ab.step_down_scaler(10.0, 10.0, 0.5) is None

    seen_sizes: list[int] = []

    def _run_once(sub: list[int]) -> list[int]:
        seen_sizes.append(len(sub))
        if len(sub) > 1:
            raise RuntimeError("CUDA out of memory")
        return [x * 10 for x in sub]

    out = ab.run_items_recovering_oom(
        [1, 2, 3, 4],
        run_once_fn=_run_once,
        evict_and_release_vram=lambda: "released",
        backoff_scalers=lambda _f: False,
        item_noun="items",
        same_batch_retry=False,
        scaler_backoff_steps=0,
        on_single_item_oom=lambda x, _msg, _rep: [-x],
    )
    assert out == [10, 20, 30, 40]
    assert seen_sizes == [4, 2, 1, 1, 2, 1, 1]

    class _StubMace:
        model_name = "mace_matpes_0"
        dispersion_xc = None

    monkeypatch.setattr(tsp, "is_mace_like_calculator", lambda _c: True)
    monkeypatch.setattr(tsp, "is_uma_like_calculator", lambda _c: False)
    monkeypatch.setattr(tsp, "is_upet_like_calculator", lambda _c: False)
    monkeypatch.setattr(
        "scgo.calculators.mace_helpers.try_extract_torchsim_model_from_mace_calculator",
        lambda _c: None,
    )
    monkeypatch.setattr(tsh, "TorchSimBatchRelaxer", lambda **kw: kw)
    with caplog.at_level("WARNING", logger="scgo.calculators.torchsim_helpers"):
        tsh.build_torchsim_relaxer(
            _StubMace(), fmax=0.05, max_steps=10, expected_max_atoms=4
        )
    assert any(
        "Could not extract live MACE module" in r.getMessage() for r in caplog.records
    )

    ab.register_torchsim_warning_filters()
    ab.register_torchsim_warning_filters()
    runners_filters = logging.getLogger("torch_sim.runners").filters
    assert runners_filters.count(ab._UNCONVERGED_RUNNERS_LOG_FILTER) == 1

    captured_lines: list[str] = []

    def _noisy() -> str:
        print(f"{ab.MODEL_MEMORY_ESTIMATION} 128 MiB")
        return "quiet_ok"

    res = ab.call_torchsim_quiet(_noisy, on_complete=captured_lines.extend)
    assert res == "quiet_ok"
    assert any(ab.MODEL_MEMORY_ESTIMATION in line for line in captured_lines)


def test_resolve_default_model_validation_guards() -> None:
    """resolve_default_model rejects missing fairchem/upet model names and unknown kinds."""
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from scgo.calculators.torchsim_models import resolve_default_model
    from scgo.exceptions import SCGOValidationError

    base: dict[str, Any] = {
        "model": None,
        "model_kind": "fairchem",
        "device": "cpu",
        "dtype": None,
        "mace_model_name": "mace_mp_small",
        "dispersion_xc": None,
        "fairchem_model_name": None,
        "fairchem_task_name": "omat",
        "upet_model_name": None,
        "upet_version": None,
        "upet_checkpoint_path": None,
    }
    with pytest.raises(SCGOValidationError, match="fairchem_model_name"):
        resolve_default_model(SimpleNamespace(**base))
    with pytest.raises(
        SCGOValidationError, match="upet_model_name|upet_checkpoint_path"
    ):
        resolve_default_model(SimpleNamespace(**{**base, "model_kind": "upet"}))
    with pytest.raises(SCGOValidationError, match="Unknown model_kind"):
        resolve_default_model(SimpleNamespace(**{**base, "model_kind": "unknown_mlip"}))


def test_torchsim_custom_energy_convergence_eviction_and_finalize_regressions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom energy convergence_fn, batcher eviction, constraint validation, finalize forces, and relaxer kwargs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from types import SimpleNamespace

    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.calculators import torchsim_helpers as tsh
    from scgo.calculators.torchsim_autobatch import evict_batcher_cached_states
    from scgo.calculators.torchsim_constraints import (
        TorchSimFixBondLengths,
        build_torchsim_point_group_from_ase_batch,
    )
    from scgo.calculators.torchsim_params import _finalize_torchsim_atoms
    from scgo.exceptions import SCGOValidationError
    from scgo.symmetry.constraints import PointGroupProjection
    from scgo.utils import torchsim_policy as tsp

    monkeypatch.setattr(
        "scgo.utils.mlip_extras.ensure_torchsim_version", lambda *_a, **_k: None
    )

    def _energy_conv(state: Any, last_energy: Any) -> Any:
        if last_energy is None:
            raise TypeError("last_energy cannot be None")
        return torch.abs(state.energy - last_energy) < 1e-3

    dummy_model = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float64, compute_stress=False
    )
    relaxer = tsh.TorchSimBatchRelaxer(
        model=dummy_model,
        device="cpu",
        dtype=torch.float64,
        runner_kwargs={"convergence_fn": _energy_conv},
    )
    assert not hasattr(relaxer, "_last_custom_convergence_energy")
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])

    class _ConvState:
        def __init__(
            self, energy: list[float], orig_idx: list[int] | None = None
        ) -> None:
            self.energy = torch.tensor(energy, dtype=torch.float64)
            self.forces = torch.zeros((2 * len(energy), 3), dtype=torch.float64)
            self.system_extras: dict[str, Any] = (
                {"scgo_orig_idx": torch.tensor(orig_idx, dtype=torch.long)}
                if orig_idx is not None
                else {}
            )

        def to_atoms(self) -> list[Atoms]:
            return [atoms.copy() for _ in range(len(self.energy))]

    def _fake_opt(*, system: Any, model: Any, optimizer: Any, **kw: Any) -> Any:
        _ = (system, model, optimizer)
        st = _ConvState([-1.0])
        kw["convergence_fn"](st, torch.tensor([-1.0001], dtype=torch.float64))
        return st

    relaxer._ts = SimpleNamespace(optimize=_fake_opt)
    _, cap1, le1 = relaxer._run_optimize_with_step_counting(
        [atoms], [atoms], {"convergence_fn": _energy_conv}
    )
    assert relaxer._evaluate_batch_convergence(
        _ConvState([-1.0]),
        [atoms],
        [-1.0],
        [0.0],
        {"convergence_fn": _energy_conv},
        captured_custom_convergence=cap1,
        last_custom_convergence_energy=le1,
    ) == [True]

    def _fake_staggered(*, system: Any, model: Any, optimizer: Any, **kw: Any) -> Any:
        _ = (model, optimizer)
        assert system.system_extras["scgo_orig_idx"].tolist() == [0, 1]
        kw["convergence_fn"](
            _ConvState([-1.0, -2.0], orig_idx=[0, 1]),
            torch.tensor([-1.0001, -2.5], dtype=torch.float64),
        )
        kw["convergence_fn"](
            _ConvState([-2.1], orig_idx=[1]),
            torch.tensor([-2.3], dtype=torch.float64),
        )
        return _ConvState([-1.0, -2.1], orig_idx=[0, 1])

    relaxer._ts = SimpleNamespace(optimize=_fake_staggered)
    _, cap2, le2 = relaxer._run_optimize_with_step_counting(
        [atoms, atoms.copy()],
        _ConvState([-1.0, -2.0]),
        {"convergence_fn": _energy_conv},
    )
    assert relaxer._evaluate_batch_convergence(
        _ConvState([-1.0, -2.1], orig_idx=[0, 1]),
        [atoms, atoms.copy()],
        [-1.0, -2.1],
        [0.0, 0.2],
        {"convergence_fn": _energy_conv},
        captured_custom_convergence=cap2,
        last_custom_convergence_energy=le2,
    ) == [True, False]

    # Batcher cache eviction & constraint validation / snap_in_place.
    in_flight = SimpleNamespace(
        _batched="buf", _first_batch="first", states_iterator="it", _pending=["a"]
    )
    binning = SimpleNamespace(batched_states=[["s0"]])
    evict_batcher_cached_states(in_flight, binning, None, False)
    assert in_flight._batched is None and in_flight._pending == []
    assert binning.batched_states == []

    with pytest.raises(SCGOValidationError, match="bond_lengths"):
        TorchSimFixBondLengths(torch.tensor([[0, 1]]), torch.tensor(1.5))
    with pytest.raises(SCGOValidationError, match="bond_lengths"):
        TorchSimFixBondLengths(torch.tensor([[0, 1]]), torch.tensor([[1.5, 2.0]]))

    td = Atoms(
        "Pt4",
        positions=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.02]],
    )
    orig = td.get_positions().copy()
    assert build_torchsim_point_group_from_ase_batch([td], "Td", tol=0.5) is not None
    assert np.allclose(td.get_positions(), orig)
    td_snap = td.copy()
    assert (
        build_torchsim_point_group_from_ase_batch(
            [td_snap], "Td", tol=0.5, snap_in_place=True
        )
        is not None
    )
    assert not np.allclose(td_snap.get_positions(), orig)

    # _finalize_torchsim_atoms clears stale forces when forces=None.
    stale = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    stale.arrays["forces"] = np.ones((2, 3))
    stale.calc = SinglePointCalculator(stale, energy=-2.0, forces=np.ones((2, 3)))
    finalized = _finalize_torchsim_atoms(stale, stale.copy(), -1.5, forces=None)
    assert "forces" not in finalized.arrays
    assert finalized.calc is not None and "forces" not in finalized.calc.results
    assert finalized.get_potential_energy() == pytest.approx(-1.5)

    # build_torchsim_relaxer must not pin max_atoms_to_try when autobatcher=True.
    captured_init: dict[str, Any] = {}
    with monkeypatch.context() as mp:
        mp.setattr(tsp, "is_mace_like_calculator", lambda _c: True)
        mp.setattr(tsp, "is_uma_like_calculator", lambda _c: False)
        mp.setattr(tsp, "is_upet_like_calculator", lambda _c: False)
        mp.setattr(
            "scgo.calculators.mace_helpers.try_extract_torchsim_model_from_mace_calculator",
            lambda _c: dummy_model,
        )
        mp.setattr(
            tsh, "TorchSimBatchRelaxer", lambda **kw: captured_init.update(kw) or kw
        )
        tsh.build_torchsim_relaxer(
            SimpleNamespace(model_name="mace_mp_small", dispersion_xc=None),
            fmax=0.05,
            max_steps=10,
            expected_max_atoms=12,
            torchsim_params={"autobatcher": True},
        )
    assert "max_atoms_to_try" not in captured_init
    assert captured_init.get("expected_max_atoms") == 12

    rel_pg = tsh.TorchSimBatchRelaxer(
        model=dummy_model, device="cpu", target_point_group="   "
    )
    td_atoms = Atoms(
        "Pt4", positions=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    )
    td_atoms.set_constraint(PointGroupProjection(td_atoms, "Td"))
    with pytest.raises(SCGOValidationError, match="PointGroupProjection"):
        rel_pg._prepare_batch_atoms([td_atoms])
