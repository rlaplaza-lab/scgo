"""Tests for TorchSim helper functionality.

These tests verify the TorchSimBatchRelaxer interface. torch-sim-atomistic is a
mandatory dependency, so the native autobatching API is always importable. GPU
tests are gated behind ``requires_cuda`` and run on the Kaggle GPU CI (see
.github/workflows/kaggle-gpu.yml).
"""

from __future__ import annotations

from typing import Any

import pytest


def test_infer_mace_model_name_from_calculator() -> None:
    from ase.calculators.calculator import Calculator

    from scgo.calculators.mace_helpers import infer_mace_model_name_from_calculator

    class FakeMace(Calculator):
        def __init__(self, model_name: str) -> None:
            super().__init__(name=f"MACE-{model_name}")
            self.implemented_properties = []
            self.model_name = model_name

    calc = FakeMace("small")
    assert infer_mace_model_name_from_calculator(calc) == "small"
    calc.model_name = "mace_matpes_0"
    assert infer_mace_model_name_from_calculator(calc) == "mace_matpes_0"


def test_infer_uma_model_name_from_calculator() -> None:
    from types import SimpleNamespace

    from ase.calculators.calculator import Calculator

    from scgo.calculators.uma_helpers import infer_uma_model_name_from_calculator

    class FakeUma(Calculator):
        def __init__(self, model_name: str) -> None:
            super().__init__()
            self.implemented_properties = []
            self.model_name = model_name

    calc = FakeUma("uma-s-1p2")
    assert infer_uma_model_name_from_calculator(calc) == "uma-s-1p2"
    # ASE Calculator.name is a read-only property; name-prefix fallback uses
    # duck-typed objects (e.g. mocks) that expose a string name.
    duck_uma: Any = SimpleNamespace(name="UMA-uma-s-1p2")
    assert infer_uma_model_name_from_calculator(duck_uma) == "uma-s-1p2"


def test_infer_upet_model_name_from_calculator() -> None:
    from types import SimpleNamespace

    from ase.calculators.calculator import Calculator

    from scgo.calculators.upet_helpers import infer_upet_model_name_from_calculator

    class FakeUpet(Calculator):
        def __init__(self, model_name: str) -> None:
            super().__init__()
            self.implemented_properties = []
            self.model_name = model_name

    calc = FakeUpet("pet-mad-s")
    assert infer_upet_model_name_from_calculator(calc) == "pet-mad-s"
    duck_upet: Any = SimpleNamespace(name="UPET-pet-mad-s-v1.6.0")
    assert infer_upet_model_name_from_calculator(duck_upet) == "pet-mad-s"


def test_try_extract_torchsim_model_from_mace_calculator() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from scgo.calculators.mace_helpers import (
        MACE,
        try_extract_torchsim_model_from_mace_calculator,
    )

    assert not hasattr(MACE, "_mace_calc")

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


def test_try_extract_torchsim_model_from_uma_calculator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch

    from scgo.calculators import uma_helpers as uh

    predictor = object()
    calc: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device=None,
        inference_settings="batch",
    )

    class FakeFairChemModel(torch.nn.Module):
        """Mirrors the real ``FairChemModel``, which is an ``nn.Module``."""

    fairchem_mod = SimpleNamespace(FairChemModel=FakeFairChemModel)
    monkeypatch.setitem(sys.modules, "torch_sim.models.fairchem", fairchem_mod)
    result = uh.try_extract_torchsim_model_from_uma_calculator(calc)

    assert isinstance(result, FakeFairChemModel)
    assert result.predictor is predictor
    assert result.task_name == "oc25"
    assert result._compute_forces is True

    calc_missing = MagicMock(spec=["_inner"])
    calc_missing._inner = MagicMock(spec=[])
    assert uh.try_extract_torchsim_model_from_uma_calculator(calc_missing) is None


def test_try_extract_torchsim_model_from_upet_calculator() -> None:
    from types import ModuleType, SimpleNamespace
    from unittest.mock import MagicMock, patch

    from scgo.calculators import upet_helpers as uh

    atomistic = object()
    meta_calc = SimpleNamespace(model=atomistic, device="cpu")
    upet_inner = SimpleNamespace(calculator=meta_calc, non_conservative=False)
    calc: Any = SimpleNamespace(_inner=upet_inner, non_conservative=False, device=None)

    fake_metatomic = MagicMock(return_value="wrapped")
    neighbors_mod: Any = ModuleType("metatomic_torchsim._neighbors")
    neighbors_mod.HAS_NVALCHEMIOPS = True
    root_mod: Any = ModuleType("metatomic_torchsim")
    root_mod.MetatomicModel = fake_metatomic
    root_mod._neighbors = neighbors_mod

    with patch.dict(
        "sys.modules",
        {
            "metatomic_torchsim": root_mod,
            "metatomic_torchsim._neighbors": neighbors_mod,
        },
    ):
        result = uh.try_extract_torchsim_model_from_upet_calculator(calc)

    assert result == "wrapped"
    fake_metatomic.assert_called_once()
    assert fake_metatomic.call_args[0][0] is atomistic
    # CUDA nvalchemiops stays enabled for 0D/3D systems in TorchSim 0.7.0.
    assert neighbors_mod.HAS_NVALCHEMIOPS is True

    calc_missing = MagicMock(spec=["_inner"])
    calc_missing._inner = MagicMock(spec=[])
    with patch.dict(
        "sys.modules",
        {
            "metatomic_torchsim": root_mod,
            "metatomic_torchsim._neighbors": neighbors_mod,
        },
    ):
        assert uh.try_extract_torchsim_model_from_upet_calculator(calc_missing) is None


@pytest.mark.requires_mace
def test_torchsim_basic_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test basic TorchSimBatchRelaxer initialization without downloading weights."""
    import torch
    from torch_sim.models.interface import ModelInterface, SumModel

    from scgo.calculators.dispersion import R2SCAN_D3BJ_A1
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    class _DummyMace(ModelInterface):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            return {"energy": torch.zeros(state.n_systems)}

    from scgo.calculators import torchsim_models as tm

    monkeypatch.setattr(tm, "load_default_mace_model", lambda *_a, **_k: _DummyMace())

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        mace_model_name="mace_matpes_0",
        force_tol=0.05,
        max_steps=10,
    )
    assert relaxer.device is not None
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


class _StubBatcher:
    """Minimal autobatcher stub tracking ``max_memory_scaler``."""

    def __init__(self, max_memory_scaler: float | None = None) -> None:
        self.max_memory_scaler = max_memory_scaler


class _SingleAtomFakeState:
    """Minimal single-H ``SimState`` stand-in for ``ts.optimize`` tests."""

    def __init__(self, energy: float = 1.0) -> None:
        import torch

        self.energy = torch.tensor([energy])

    @staticmethod
    def to_atoms() -> list[Any]:
        from ase import Atoms

        return [Atoms("H", positions=[[0.0, 0.0, 0.0]])]


class _StaticFakeTS:
    """Minimal ``torch_sim`` module stand-in for ``steps=0`` static-path tests."""

    def __init__(
        self,
        *,
        captured: dict[str, Any] | None = None,
        calls: dict[str, int] | None = None,
        assert_no_optimizer: bool = False,
    ) -> None:
        self._captured = captured
        self._calls = calls
        self._assert_no_optimizer = assert_no_optimizer

    def static(self, **kwargs: Any) -> list[dict[str, Any]]:
        import torch

        if self._calls is not None:
            self._calls["static"] = self._calls.get("static", 0) + 1
        if self._assert_no_optimizer:
            assert "optimizer" not in kwargs
        if self._captured is not None:
            self._captured["autobatcher"] = kwargs["autobatcher"]
        n = len(kwargs["system"]) if isinstance(kwargs["system"], list) else 1
        return [
            {
                "potential_energy": torch.tensor([1.5]),
                "forces": torch.zeros((1, 3)),
            }
            for _ in range(n)
        ]

    def optimize(self, **kwargs: Any) -> Any:
        _ = kwargs
        if self._calls is not None:
            self._calls["optimize"] = self._calls.get("optimize", 0) + 1
        raise AssertionError("optimize must not be used for steps=0")

    def initialize_state(self, *args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise AssertionError("unused in this stub path")


def test_torchsim_optimizer_kwargs_flatten_into_runner_kwargs() -> None:
    """``optimizer_kwargs`` should be forwarded flat as **optimizer_kwargs to ts.optimize."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        optimizer_kwargs={"dt_max": 0.1},
    )
    # Flattened into the resolved runner kwargs rather than nested.
    assert relaxer._runner_kwargs.get("dt_max") == pytest.approx(0.1)
    assert "optimizer_kwargs" not in relaxer._runner_kwargs
    assert "step_kwargs" not in relaxer._runner_kwargs


def test_torchsim_unknown_model_kind_raises() -> None:
    """Unknown model_kind must raise a single validation error."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="Unknown model_kind"):
        TorchSimBatchRelaxer(device="cpu", model_kind="bogus")


def test_torchsim_autobatcher_default_off_on_cpu() -> None:
    """On CPU the default ``autobatcher=None`` disables autobatching (docs recommendation)."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
    )
    # On CPU the native batchers are never built; the runner gets a plain False.
    # A caller-supplied model is not wrapped in DFT-D3 unless asked.
    assert relaxer.dispersion_xc is None
    assert relaxer.model is not None
    assert type(relaxer.model).__name__ == "_StubModel"
    assert relaxer._runner_kwargs["autobatcher"] is False
    assert relaxer._optimize_batcher is None
    assert relaxer._static_batcher is None


def test_torchsim_autobatcher_true_on_cpu_is_disabled() -> None:
    """Passing ``autobatcher=True`` on CPU must still disable autobatching (no batcher built)."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        autobatcher=True,
    )
    assert relaxer._runner_kwargs["autobatcher"] is False


def test_torchsim_autobatcher_true_on_mps_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPS is not CUDA: native batchers must not be built (probe uses torch.cuda)."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    if getattr(torch.backends, "mps", None) is not None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    else:
        monkeypatch.setattr(
            torch.backends, "mps", SimpleNamespace(is_available=lambda: True)
        )

    relaxer = TorchSimBatchRelaxer(
        device="mps",
        model=_StubModel(),
        autobatcher=True,
    )
    assert str(relaxer.device).startswith("mps")
    assert relaxer._runner_kwargs["autobatcher"] is False
    assert relaxer._optimize_batcher is None
    assert relaxer._static_batcher is None


def test_torchsim_runner_kwargs_autobatcher_is_preserved() -> None:
    """An explicit ``runner_kwargs['autobatcher']`` is not overwritten by defaults."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    custom_batcher = object()
    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        runner_kwargs={"autobatcher": custom_batcher},
    )
    assert relaxer._runner_kwargs["autobatcher"] is custom_batcher
    assert relaxer._optimize_batcher is None


def test_torchsim_string_dtype_is_normalized() -> None:
    """String ``dtype`` values are normalized to ``torch.dtype`` in ``__post_init__``."""
    import torch

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        dtype="float64",  # type: ignore[arg-type]
        model=_StubModel(),
    )
    assert relaxer.dtype == torch.float64

    relaxer32 = TorchSimBatchRelaxer(
        device="cpu",
        dtype="float32",  # type: ignore[arg-type]
        model=_StubModel(),
    )
    assert relaxer32.dtype == torch.float32


def _make_fake_batcher_factory(captured: dict[str, Any], key: str) -> Any:
    """Return a fake batcher class that records its constructor kwargs under ``key``."""

    class _FakeAutoBatcher:
        def __init__(self, **kwargs: Any) -> None:
            captured[key] = dict(kwargs)

    return _FakeAutoBatcher


def test_torchsim_native_batchers_built_on_gpu_with_probe_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On GPU the relaxer builds InFlight and Binning batchers capped by ``expected_max_atoms``."""
    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    captured: dict = {}
    monkeypatch.setattr(
        ts, "InFlightAutoBatcher", _make_fake_batcher_factory(captured, "inflight")
    )
    monkeypatch.setattr(
        ts, "BinningAutoBatcher", _make_fake_batcher_factory(captured, "binning")
    )

    stub_model = _StubModel()
    relaxer = TorchSimBatchRelaxer(
        device="cuda",  # triggers the native batcher construction path
        model=stub_model,
        expected_max_atoms=256,
        max_memory_padding=1.05,
        autobatcher=None,
    )
    # The optimize runner gets the InFlight batcher; the static path gets Binning.
    assert relaxer._runner_kwargs["autobatcher"] is relaxer._optimize_batcher
    assert relaxer._static_batcher is not None

    inflight = captured["inflight"]
    binning = captured["binning"]
    # Both batchers receive the same GPU-probe knobs.
    assert inflight["model"] is stub_model
    assert inflight["memory_scales_with"] == "n_atoms_x_density"
    assert inflight["max_atoms_to_try"] == 256
    assert inflight["max_memory_padding"] == pytest.approx(1.05)
    assert inflight["max_memory_scaler"] is None  # estimated lazily on first use
    assert inflight["cutoff"] == pytest.approx(6.0)
    assert binning["cutoff"] == pytest.approx(6.0)
    assert binning["max_atoms_to_try"] == 256


def test_torchsim_native_batchers_forward_custom_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom ``cutoff`` is forwarded to both InFlight and Binning batchers."""
    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    captured: dict = {}
    monkeypatch.setattr(
        ts, "InFlightAutoBatcher", _make_fake_batcher_factory(captured, "inflight")
    )
    monkeypatch.setattr(
        ts, "BinningAutoBatcher", _make_fake_batcher_factory(captured, "binning")
    )

    TorchSimBatchRelaxer(
        device="cuda",
        model=_StubModel(),
        expected_max_atoms=256,
        memory_scales_with="n_edges",
        cutoff=4.0,
        autobatcher=None,
    )
    assert captured["inflight"]["cutoff"] == pytest.approx(4.0)
    assert captured["binning"]["cutoff"] == pytest.approx(4.0)


def test_torchsim_autobatcher_probe_cap_explicit_override_is_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``max_atoms_to_try`` wins over ``expected_max_atoms``."""
    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    captured: dict = {}
    monkeypatch.setattr(
        ts, "InFlightAutoBatcher", _make_fake_batcher_factory(captured, "inflight")
    )

    TorchSimBatchRelaxer(
        device="cuda",
        model=_StubModel(),
        expected_max_atoms=10_000,
        max_atoms_to_try=128,
        autobatcher=None,
    )
    assert captured["inflight"]["max_atoms_to_try"] == 128


def test_torchsim_autobatcher_probe_cap_defaults_to_five_hundred_thousand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no ``expected_max_atoms``/``max_atoms_to_try`` we cap the probe at 500k atoms."""
    import torch
    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    captured: dict = {}
    monkeypatch.setattr(
        ts, "InFlightAutoBatcher", _make_fake_batcher_factory(captured, "inflight")
    )

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        model=_StubModel(),
        autobatcher=None,
    )
    assert captured["inflight"]["max_atoms_to_try"] == 500_000
    assert captured["inflight"]["max_memory_padding"] == pytest.approx(1.0)
    assert relaxer.target_vram_fraction == pytest.approx(0.70)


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

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_k: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a, **_k: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a, **_k: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda *_a, **_k: sim_state["peak_bytes"]
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda *_a, **_k: sim_state["peak_bytes"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *_a, **_k: (sim_state["free_bytes"], sim_state["free_bytes"]),
    )

    systems = [
        Atoms("Cu100", positions=[[float(i), 0.0, 0.0] for i in range(100)])
        for _ in range(200)
    ]
    scaler_16g = relaxer._calibrate_vram_with_meta(
        systems,
        _fake_model,
        probe_cap=500_000,
        memory_scales_with="n_atoms",
        cutoff=6.0,
    )[0]
    sim_state["free_bytes"] = 80 * gib
    scaler_80g = relaxer._calibrate_vram_with_meta(
        systems,
        _fake_model,
        probe_cap=500_000,
        memory_scales_with="n_atoms",
        cutoff=6.0,
    )[0]
    assert scaler_16g is not None and scaler_80g is not None
    # 16 GiB * 0.95 = 15.2 GiB -> 1 + floor((15.2 - 1.0) / 0.5) = 29 systems (2,900 atoms)
    # 80 GiB * 0.95 = 76.0 GiB -> 1 + floor((76.0 - 1.0) / 0.5) = 151 systems (15,100 atoms)
    assert scaler_16g == pytest.approx(2_900.0)
    assert scaler_80g == pytest.approx(15_100.0)
    assert scaler_80g > 4.5 * scaler_16g

    # Verification OOM step-down backs off smoothly by 0.85x rather than 0.39x.
    sim_state["oom_above_atoms"] = 13_000
    scaler_backed_off = relaxer._calibrate_vram_with_meta(
        systems,
        _fake_model,
        probe_cap=500_000,
        memory_scales_with="n_atoms",
        cutoff=6.0,
    )[0]
    assert scaler_backed_off == pytest.approx(12_800.0)

    # Runtime scaler backoff steps down active batchers by 0.82x.
    class _DummyBatcher:
        max_memory_scaler = 10_000.0

    relaxer._optimize_batcher = _DummyBatcher()  # type: ignore[assignment]
    relaxer._get_neb_vram_state().max_memory_scaler = 5_000.0
    assert relaxer._backoff_batcher_scalers(0.82) is True
    assert relaxer._optimize_batcher.max_memory_scaler == pytest.approx(8_200.0)
    assert relaxer._get_neb_vram_state().max_memory_scaler == pytest.approx(4_100.0)


def test_torchsim_optimizer_set_correctly() -> None:
    """``optimizer_name`` resolves to the corresponding ``ts.Optimizer`` enum."""
    import enum

    import torch_sim as ts

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        optimizer_name="fire",
        force_tol=0.05,
        max_steps=10,
    )

    assert relaxer.optimizer == ts.Optimizer.fire
    assert isinstance(relaxer.optimizer, enum.Enum)


def _make_bare_relaxer(device: str = "cpu", **overrides: Any) -> Any:
    """Construct an uninitialized TorchSimBatchRelaxer shell for unit tests."""
    import torch

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer: Any = TorchSimBatchRelaxer.__new__(TorchSimBatchRelaxer)
    defaults: dict[str, Any] = {
        "device": torch.device(device),
        "dtype": torch.float64,
        "model": object(),
        "optimizer": object(),
        "model_kind": "mace",
        "force_tol": None,
        "max_steps": 100,
        "max_memory_scaler": None,
        "max_atoms_to_try": None,
        "expected_max_atoms": None,
        "memory_scales_with": "n_atoms_x_density",
        "max_memory_padding": 1.05,
        "autobatcher": False,
        "target_point_group": None,
        "symmetry_tol": 1e-3,
        "_runner_kwargs": {},
        "last_batch_relax_steps": [],
        "last_batch_converged": [],
        "_announced_autobatcher_kinds": set(),
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        setattr(relaxer, key, val)
    return relaxer


def test_single_point_uses_native_binning_batcher_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEB single-point (``steps=0``) bins ``ts.static`` via the persistent ``_static_batcher``."""
    from ase import Atoms

    relaxer = _make_bare_relaxer(device="cuda")

    class _FakeBinning:
        pass

    captured: dict[str, Any] = {}
    relaxer._ts = _StaticFakeTS(captured=captured)
    relaxer._static_batcher = _FakeBinning()
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=0)
    assert captured["autobatcher"] is relaxer._static_batcher
    assert isinstance(captured["autobatcher"], _FakeBinning)


def test_single_point_unbatched_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On CPU the single-point path passes ``autobatcher=False`` (no Binning batcher)."""
    from ase import Atoms

    relaxer = _make_bare_relaxer(device="cpu")

    captured: dict[str, Any] = {}
    relaxer._ts = _StaticFakeTS(captured=captured)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=0)
    assert captured["autobatcher"] is False


def test_build_torchsim_relaxer_uma_like_sets_fairchem_kind() -> None:
    """Factory cascade: UMA-like calc -> fairchem model_kind with shared model."""
    from unittest.mock import MagicMock, patch

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer

    shared_model = object()

    class FakeUMA:
        name = "UMA-uma-s-1p2"
        model_name = "uma-s-1p2"
        task_name = "oc25"
        device = "cpu"

        def __init__(self) -> None:
            self._inner: object | None = object()

    calc = FakeUMA()
    original_inner = calc._inner
    captured: dict = {}

    def _fake_relaxer(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock(**kwargs)

    with (
        patch(
            "scgo.utils.torchsim_policy.is_uma_like_calculator",
            return_value=True,
        ),
        patch(
            "scgo.calculators.uma_helpers.try_extract_torchsim_model_from_uma_calculator",
            return_value=shared_model,
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            side_effect=_fake_relaxer,
        ),
    ):
        relaxer = build_torchsim_relaxer(
            calc,
            fmax=0.05,
            max_steps=50,
            expected_max_atoms=100,
        )

    assert relaxer is not None
    assert captured["model_kind"] == "fairchem"
    assert captured["fairchem_model_name"] == "uma-s-1p2"
    assert captured["fairchem_task_name"] == "oc25"
    assert captured["model"] is shared_model
    assert captured["device"] == "cpu"
    assert captured["force_tol"] == 0.05
    assert captured["max_steps"] == 50
    # Caller-owned calculator must remain usable (not mutated).
    assert calc._inner is original_inner


def test_build_torchsim_relaxer_uma_suppresses_warning_only_for_nitro_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nitro/merge_mole intentional skip emits no WARNING; genuine failure warns."""
    import logging
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer

    for settings in ("default", SimpleNamespace(merge_mole=True)):
        calc = SimpleNamespace(
            model_name="uma-s-1p2",
            task_name="oc25",
            device="cpu",
            inference_settings=settings,
        )
        caplog.clear()
        with (
            patch(
                "scgo.utils.torchsim_policy.is_uma_like_calculator",
                return_value=True,
            ),
            patch(
                "scgo.calculators.uma_helpers.try_extract_torchsim_model_from_uma_calculator",
                return_value=None,
            ),
            patch(
                "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
                side_effect=lambda **kw: MagicMock(**kw),
            ),
            caplog.at_level(
                logging.WARNING, logger="scgo.calculators.torchsim_helpers"
            ),
        ):
            build_torchsim_relaxer(calc, fmax=0.05, max_steps=10, expected_max_atoms=32)
        assert "Could not extract live FairChem predictor" not in caplog.text

    broken_batch_calc = SimpleNamespace(
        model_name="uma-s-1p2",
        task_name="oc25",
        device="cpu",
        inference_settings="batch",
    )
    caplog.clear()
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
        build_torchsim_relaxer(
            broken_batch_calc, fmax=0.05, max_steps=10, expected_max_atoms=32
        )
    assert "Could not extract live FairChem predictor" in caplog.text


def test_build_torchsim_relaxer_mace_preserves_dispersion_and_device() -> None:
    """Raw MACECalculator keeps r2scan-D3 on matpes; explicit dispersion_xc=None honored."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer

    captured: dict[str, Any] = {}

    def _fake_relaxer(**kwargs: Any) -> Any:
        captured.clear()
        captured.update(kwargs)
        return MagicMock(**kwargs)

    # Raw MACECalculator has no dispersion_xc attribute -> keeps matpes r2scan default.
    raw_calc = SimpleNamespace(model_name="mace_matpes_0", device="cpu")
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
        build_torchsim_relaxer(raw_calc, fmax=0.05, max_steps=20, expected_max_atoms=50)
    assert captured["device"] == "cpu"
    assert captured["dispersion_xc"] == "r2scan"

    # SCGO MACE with explicit dispersion_xc=None propagates None.
    scgo_calc = SimpleNamespace(
        model_name="mace_matpes_0", device="cpu", dispersion_xc=None
    )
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
        build_torchsim_relaxer(
            scgo_calc, fmax=0.05, max_steps=20, expected_max_atoms=50
        )
    assert captured["dispersion_xc"] is None


def test_load_fairchem_for_relaxer_validates_uma_task() -> None:
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="omol"):
        TorchSimBatchRelaxer(
            device="cpu",
            model_kind="fairchem",
            fairchem_model_name="uma-s-1p2p1-ft-d4rev",
            fairchem_task_name="oc25",
        )


def test_validate_torchsim_params_rejects_unknown_keys() -> None:
    """Unknown ``torchsim_params`` keys fail fast with ``SCGOConfigurationError``."""
    from scgo.calculators.torchsim_helpers import _validate_torchsim_params
    from scgo.exceptions import SCGOConfigurationError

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


def test_validate_torchsim_params_none_returns_empty() -> None:
    """No ``torchsim_params`` yields an empty dict."""
    from scgo.calculators.torchsim_helpers import _validate_torchsim_params

    assert _validate_torchsim_params(None) == {}
    assert _validate_torchsim_params({}) == {}


@pytest.mark.requires_mace
def test_ensure_torchsim_mace_wrapper_does_not_upcast_shared_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapping must not cast the live ASE calculator's weights in place."""
    import torch
    import torch_sim.models.mace as ts_mace

    from scgo.calculators.torchsim_models import ensure_torchsim_mace_wrapper

    class _FakeMaceModel:
        """Mirrors ``MaceModel``: casts the module it is given, in place."""

        def __init__(
            self,
            *,
            model: Any,
            device: Any,
            dtype: Any,
            compute_forces: bool,
            compute_stress: bool,
        ) -> None:
            self.model = model.to(dtype=dtype)
            self.device = device
            self.dtype = dtype
            self.compute_forces = compute_forces
            self.compute_stress = compute_stress

    monkeypatch.setattr(ts_mace, "MaceModel", _FakeMaceModel)

    source = _make_fake_mace_module()
    assert next(source.parameters()).dtype == torch.float32

    wrapper = ensure_torchsim_mace_wrapper(source, torch.device("cpu"), torch.float64)

    assert isinstance(wrapper, _FakeMaceModel)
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
            self.model = model
            self.device = device
            self.dtype = dtype
            self.compute_forces = compute_forces
            self.compute_stress = compute_stress

    monkeypatch.setattr(ts_mace, "MaceModel", _FakeMaceModel)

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
    assert isinstance(wrapper_match, _FakeMaceModel)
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


def test_relaxer_max_steps_is_resolved_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutating ``relaxer.max_steps`` after construction takes effect on subsequent calls."""
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        max_steps=3,
        force_tol=None,
    )
    # max_steps is resolved per call rather than stored in _runner_kwargs.
    assert "max_steps" not in relaxer._runner_kwargs

    captured: list[dict[str, Any]] = []

    class _FakeTS:
        def optimize(self, **kwargs: Any) -> _SingleAtomFakeState:
            captured.append(kwargs)
            return _SingleAtomFakeState(energy=1.25)

    relaxer._ts = _FakeTS()  # type: ignore[assignment]
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    relaxer.relax_batch([atoms])
    assert captured[-1]["max_steps"] == 3

    relaxer.max_steps = 7
    relaxer.relax_batch([atoms])
    assert captured[-1]["max_steps"] == 7

    # An explicit per-call override still wins over the field.
    relaxer.relax_batch([atoms], steps=2)
    assert captured[-1]["max_steps"] == 2


def test_relaxer_runner_kwargs_max_steps_seeds_the_field() -> None:
    """A caller-supplied ``runner_kwargs['max_steps']`` seeds ``relaxer.max_steps``."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        max_steps=100,
        runner_kwargs={"max_steps": 42},
    )
    assert "max_steps" not in relaxer._runner_kwargs
    assert relaxer.max_steps == 42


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

    relaxer = _make_bare_relaxer(device="cpu", max_steps=1)

    class _FakeState:
        energy = torch.tensor([-1.0, -2.0])
        forces = torch.zeros((4, 3))

        @staticmethod
        def to_atoms() -> list[Atoms]:
            # ``SimState.to_atoms`` returns bare Atoms: no tags, no constraints,
            # no info.
            return [
                Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])
                for _ in range(2)
            ]

    class _FakeTS:
        @staticmethod
        def generate_force_convergence_fn(**_kwargs: Any) -> Any:
            return None

        def optimize(self, **_kwargs: Any) -> _FakeState:
            return _FakeState()

    relaxer._ts = _FakeTS()
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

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


def test_relax_batch_steps_zero_routes_to_static(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``steps=0`` must use ``ts.static``, not ``optimize(max_steps=0)``."""
    import numpy as np
    from ase import Atoms

    relaxer = _make_bare_relaxer(
        device="cpu",
        _runner_kwargs={"max_steps": 100},
        _static_batcher=None,
    )

    calls = {"static": 0, "optimize": 0}
    relaxer._ts = _StaticFakeTS(calls=calls, assert_no_optimizer=True)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    results = relaxer.relax_batch([atoms], steps=0)
    assert calls["static"] == 1
    assert calls["optimize"] == 0
    assert len(results) == 1
    energy, out = results[0]
    assert energy == pytest.approx(1.5)
    assert np.allclose(out.get_positions(), [[0.0, 0.0, 0.0]])
    assert "forces" in out.arrays
    assert relaxer.last_batch_relax_steps == [0]


def test_single_point_unbatched_when_autobatcher_false_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``autobatcher=False`` on GPU (no ``_static_batcher``) still passes False."""
    from ase import Atoms

    # Note: ``_static_batcher`` is intentionally absent (autobatcher=False).
    relaxer = _make_bare_relaxer(
        device="cuda",
        _runner_kwargs={"autobatcher": False},
    )

    captured: dict[str, Any] = {}
    relaxer._ts = _StaticFakeTS(captured=captured)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=0)
    assert captured["autobatcher"] is False


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_torchsim_native_autobatching_on_gpu() -> None:
    """Native torch-sim autobatching on GPU relaxes a structure with built-in LennardJonesModel."""
    import torch
    import torch_sim as ts
    from ase.build import bulk
    from torch_sim.models.lennard_jones import LennardJonesModel

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    dev = torch.device("cuda")
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=8.5,
        device=dev,
        compute_forces=True,
        compute_stress=True,
    )

    relaxer = TorchSimBatchRelaxer(
        model=model,
        model_kind="mace",
        force_tol=0.1,
        max_steps=3,
        expected_max_atoms=2_000,
        memory_scales_with="n_atoms_x_density",
        max_memory_padding=1.05,
        device=dev,
        dtype=torch.float64,
        autobatcher=None,
    )

    # Native batchers are built once and reused (the NEB single-point path relies
    # on the Binning batcher; optimize relies on the InFlight batcher).
    assert isinstance(relaxer._optimize_batcher, ts.InFlightAutoBatcher)
    assert isinstance(relaxer._static_batcher, ts.BinningAutoBatcher)
    # Scaler is estimated lazily on first use.
    assert relaxer._optimize_batcher.max_memory_scaler is None

    tiny = [bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))]
    out = relaxer.relax_batch(tiny, steps=3)
    assert len(out) == 1
    energy, atoms = out[0]
    assert torch.isfinite(torch.as_tensor(energy)).all()
    assert len(atoms) == len(tiny[0])


def test_relax_batch_retries_on_max_metric_sticky_scaler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A too-tight sticky scaler must re-probe once, not hard-crash.

    torch-sim's InFlight/Binning ``max_memory_scaler`` is estimated once and then
    stays sticky; a later larger batch raises ``ValueError("... > max_metric ...")``
    instead of being re-binned. The relaxer must reset the scalers and retry the
    call rather than surfacing an uncaught error that ``parallel_neb`` would treat
    as an ordinary "search failed".
    """
    from ase import Atoms

    relaxer = _make_bare_relaxer(
        device="cpu",
        _runner_kwargs={"max_steps": 100},
    )

    calls = {"count": 0}

    class _FakeTS:
        def optimize(self, **kwargs: Any) -> _SingleAtomFakeState:
            _ = kwargs
            calls["count"] += 1
            if calls["count"] == 1:
                raise ValueError(
                    "Max metric of system with index 0 in states: 914.0 is greater "
                    "than max_metric 605.0, please set a larger max_metric"
                )
            return _SingleAtomFakeState(energy=1.0)

    relaxer._ts = _FakeTS()
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    relaxer._optimize_batcher = _StubBatcher(605.0)
    relaxer._static_batcher = _StubBatcher(605.0)
    releases: list[str] = []
    oom_seen: list[BaseException] = []

    def _release(logger: Any = None) -> str:
        _ = logger
        releases.append("release")
        return "before -> after"

    def _oom(exc: BaseException) -> bool:
        oom_seen.append(exc)
        return False

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        _release,
    )
    monkeypatch.setattr("scgo.calculators.torchsim_helpers.is_cuda_oom_error", _oom)

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    results = relaxer.relax_batch([atoms])
    assert calls["count"] == 2
    assert len(results) == 1
    assert releases == ["release"]
    assert oom_seen == []
    assert relaxer._optimize_batcher.max_memory_scaler is None
    assert relaxer._static_batcher.max_memory_scaler is None
    assert relaxer.max_memory_scaler is None


def test_single_point_retries_on_max_metric_sticky_scaler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ts.static`` must re-probe once on a sticky max_metric ValueError."""
    import torch
    from ase import Atoms

    relaxer = _make_bare_relaxer(device="cpu")

    calls = {"count": 0}

    class _FakeTS:
        def static(self, **kwargs: Any) -> list[dict[str, Any]]:
            calls["count"] += 1
            if calls["count"] == 1:
                raise ValueError(
                    "Max metric of system with index 0 in states: 914.0 is greater "
                    "than max_metric 605.0, please set a larger max_metric"
                )
            n = len(kwargs["system"]) if isinstance(kwargs["system"], list) else 1
            return [
                {
                    "potential_energy": torch.tensor([1.5]),
                    "forces": torch.zeros((1, 3)),
                }
                for _ in range(n)
            ]

        def optimize(self, **kwargs: Any) -> Any:
            _ = kwargs
            raise AssertionError("optimize must not be used for steps=0")

    relaxer._ts = _FakeTS()
    relaxer._static_batcher = _StubBatcher(605.0)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)
    releases: list[str] = []
    oom_seen: list[BaseException] = []

    def _release(logger: Any = None) -> str:
        _ = logger
        releases.append("release")
        return "before -> after"

    def _oom(exc: BaseException) -> bool:
        oom_seen.append(exc)
        return False

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        _release,
    )
    monkeypatch.setattr("scgo.calculators.torchsim_helpers.is_cuda_oom_error", _oom)

    results = relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=0)
    assert calls["count"] == 2
    assert len(results) == 1
    assert releases == ["release"]
    assert oom_seen == []
    assert relaxer._static_batcher.max_memory_scaler is None


def _make_lj_relaxer(max_steps: int = 10, force_tol: float = 0.05) -> Any:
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
        model_kind="mace",
        device=torch.device("cpu"),
        force_tol=force_tol,
        max_steps=max_steps,
    )


def test_torchsim_fixbondlengths_preserved_during_relaxation() -> None:
    """FixBondLengths bond length is held within 1e-5 A through FP32 relaxation."""
    from ase import Atoms
    from ase.constraints import FixBondLengths

    relaxer = _make_lj_relaxer(max_steps=10)

    init_length = 1.5
    atoms = Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, init_length]], cell=[20, 20, 20]
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))

    results = relaxer.relax_batch([atoms])
    assert len(results) == 1
    _energy, relaxed = results[0]

    final_length = relaxed.get_distance(0, 1)
    assert abs(final_length - init_length) <= 1e-5


def test_torchsim_fixbondlengths_survives_upet_zeroed_slab_cell() -> None:
    """UPET cell prep zeros vacuum; FIRE + FixBondLengths must still relax."""
    import torch
    from ase import Atoms
    from ase.constraints import FixBondLengths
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
    relaxer = TorchSimBatchRelaxer(
        model=model,
        model_kind="upet",
        device=torch.device("cpu"),
        force_tol=0.05,
        max_steps=10,
    )

    init_length = 0.96
    atoms = Atoms(
        "OH",
        positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0 + init_length]],
        cell=[10.0, 10.0, 20.0],
        pbc=(True, True, False),
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))

    results = relaxer.relax_batch([atoms])
    assert len(results) == 1
    _energy, relaxed = results[0]
    assert abs(relaxed.get_distance(0, 1, mic=True) - init_length) <= 1e-5
    # Storage cell/PBC restored after metatomic prep.
    assert list(relaxed.pbc) == [True, True, False]
    assert relaxed.cell[2, 2] == pytest.approx(20.0)


def test_torchsim_fixbondlengths_preserved_in_batch() -> None:
    """Both FixAtoms and FixBondLengths survive in a batched relax."""
    import torch
    from ase import Atoms
    from ase.constraints import FixAtoms, FixBondLengths

    relaxer = _make_lj_relaxer(max_steps=10)

    # s0: H2 with a fixed bond (atom 1 is free to rotate/translate).
    s0 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.3]], cell=[20, 20, 20])
    s0.set_constraint(FixBondLengths([(0, 1)]))
    # s1: H2 with atom 0 fixed (atom 1 must move toward the LJ well).
    s1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], cell=[20, 20, 20])
    fixed_pos = s1.positions[0].copy()
    s1.set_constraint(FixAtoms(indices=[0]))

    results = relaxer.relax_batch([s0, s1])
    assert len(results) == 2

    _e0, r0 = results[0]
    assert abs(r0.get_distance(0, 1) - 1.3) <= 1e-5

    _e1, r1 = results[1]
    # Fixed atom must not move; the free atom is pulled to the LJ equilibrium.
    moved = torch.linalg.norm(
        torch.as_tensor(r1.positions[0]) - torch.as_tensor(fixed_pos)
    ).item()
    assert moved <= 1e-6
    dist_1 = r1.get_distance(0, 1)
    assert 1.5 < dist_1 < 4.0
    # Per-system step counts & convergence tags are recorded on FIRE runs.
    assert len(relaxer.last_batch_relax_steps) == 2
    assert all(s > 0 for s in relaxer.last_batch_relax_steps)
    assert len(relaxer.last_batch_converged) == 2
    from scgo.metadata.atoms import get_tag

    assert get_tag(r0, "relaxation_steps") == relaxer.last_batch_relax_steps[0]
    assert get_tag(r0, "final_fmax") is not None
    assert isinstance(get_tag(r0, "relax_converged"), bool)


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


def test_torchsim_fixatoms_and_fixbondlengths_together_keeps_frozen_atom_fixed() -> (
    None
):
    """Combined FixAtoms([0]) + FixBondLengths([(0,1)]) keeps atom 0 at origin."""
    import numpy as np
    from ase import Atoms
    from ase.constraints import FixAtoms, FixBondLengths

    relaxer = _make_lj_relaxer(max_steps=10)
    init_length = 1.5
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, init_length]],
        cell=[20.0, 20.0, 20.0],
    )
    atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(0, 1)])])

    _energy, relaxed = relaxer.relax_batch([atoms])[0]
    assert np.allclose(relaxed.positions[0], [0.0, 0.0, 0.0], atol=1e-10)
    assert relaxed.get_distance(0, 1) == pytest.approx(init_length, abs=1e-5)


def test_relax_batch_fixatoms_with_autograd_forces() -> None:
    """Conservative autograd forces (detached per ModelInterface 0.7.0) + FixAtoms work cleanly."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from ase import Atoms
    from ase.constraints import FixAtoms
    from torch_sim.models.interface import ModelInterface, _check_output_detached

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    class AutogradForcesModel(ModelInterface):
        def __init__(self, device: Any, dtype: Any) -> None:
            super().__init__()
            self._device = torch.device(device)
            self._dtype = dtype
            self._compute_forces = True
            self._compute_stress = False
            self._memory_scales_with = "n_atoms"

        def forward(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            pos = state.positions.detach().to(dtype=self._dtype).requires_grad_(True)
            # Minimum at (1.5, 1.5, 1.5) so atom 0 at (0, 0, 0) feels a strong force.
            per_atom = (pos - 1.5).pow(2).sum(dim=-1)
            energy = torch.zeros(state.n_systems, device=pos.device, dtype=pos.dtype)
            energy = energy.index_add(0, state.system_idx, per_atom)
            (forces,) = torch.autograd.grad(energy.sum(), pos)
            return {"energy": energy.detach(), "forces": (-forces).detach()}

    import numpy as np

    def _h2(z_extra: float) -> Atoms:
        atoms = Atoms(
            "H2",
            positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 + z_extra]],
            cell=[10.0, 10.0, 10.0],
        )
        atoms.set_constraint(FixAtoms(indices=[0]))
        return atoms

    import torch_sim as ts

    model = AutogradForcesModel(device="cpu", dtype=torch.float64)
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
        assert isinstance(energy, float)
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
    relaxer = _make_bare_relaxer(
        device="cuda",
        max_atoms_to_try=256,
        expected_max_atoms=256,
        max_steps=10,
        _runner_kwargs={"max_steps": 10},
    )

    class _FakeTS:
        def optimize(self, **kwargs: Any) -> _SingleAtomFakeState:
            _ = kwargs
            print(
                "Model Memory Estimation: Running forward pass on state with 1 atoms."
            )
            relaxer._optimize_batcher.max_memory_scaler = 42.5
            return _SingleAtomFakeState(energy=1.0)

        def static(self, **kwargs: Any) -> list[dict[str, Any]]:
            _ = kwargs
            print(
                "Model Memory Estimation: Running forward pass on state with 1 atoms."
            )
            relaxer._static_batcher.max_memory_scaler = 18.0
            return [
                {
                    "potential_energy": torch.tensor([1.5]),
                    "forces": torch.zeros((1, 3)),
                }
            ]

    relaxer._ts = _FakeTS()
    relaxer._optimize_batcher = _StubBatcher(None)
    relaxer._static_batcher = _StubBatcher(None)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        lambda **_k: "before -> after",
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
    """Build a relaxer whose ``_relax_batch_once`` follows ``script``."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer: Any = TorchSimBatchRelaxer.__new__(TorchSimBatchRelaxer)
    relaxer._runner_kwargs = {}
    relaxer._announced_autobatcher_kinds = set()
    relaxer.last_batch_relax_steps = []
    relaxer.last_batch_converged = []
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


def _silence_oom_release(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub the one GPU release and record each call."""
    calls: list[str] = []

    def _release(logger: Any = None) -> str:
        _ = logger
        calls.append("release")
        return "before -> after"

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        _release,
    )
    return calls


def test_relax_batch_retries_warp_pool_oom_on_the_same_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 108-byte Warp pool failure is retried after the caches are released."""
    from ase import Atoms

    from scgo.utils.cuda import is_cuda_oom_error as real_is_oom

    warp_oom = RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    atoms = [
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        Atoms("H", positions=[[1.0, 0.0, 0.0]]),
    ]
    ok = [(1.0, atoms[0]), (2.0, atoms[1])]
    relaxer, calls = _relaxer_with_scripted_batch([warp_oom, ok])
    order: list[str] = []
    inner = relaxer._relax_batch_once

    def _once(atoms_list: list[Any], *, steps: Any) -> Any:
        order.append(f"once:{len(atoms_list)}")
        return inner(atoms_list, steps=steps)

    relaxer._relax_batch_once = _once

    def _release(logger: Any = None) -> str:
        _ = logger
        order.append("release")
        return "before -> after"

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        _release,
    )
    classified: list[type[BaseException]] = []

    def _spy(exc: BaseException) -> bool:
        classified.append(type(exc))
        return real_is_oom(exc)

    monkeypatch.setattr("scgo.calculators.torchsim_helpers.is_cuda_oom_error", _spy)

    assert relaxer.relax_batch(atoms) == ok
    assert calls == [2, 2]
    assert order == ["once:2", "release", "once:2"]
    assert classified == [RuntimeError]


def test_optimize_warp_oom_retries_after_one_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Warp pool error from ``optimize`` is released once, then retried.

    ``_run_with_max_metric_retry`` does not wrap the error. The original
    ``RuntimeError`` reaches ``_relax_batch_recovering``.
    """
    from ase import Atoms

    from scgo.utils.cuda import is_cuda_oom_error as real_is_oom

    relaxer = _make_bare_relaxer(
        device="cpu",
        max_memory_scaler=10.0,
        max_steps=10,
        _runner_kwargs={"max_steps": 10},
    )

    events: list[str] = []

    class _FakeTS:
        def optimize(self, **kwargs: Any) -> _SingleAtomFakeState:
            _ = kwargs
            events.append("optimize")
            if events.count("optimize") == 1:
                raise RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
            return _SingleAtomFakeState(energy=1.0)

    relaxer._ts = _FakeTS()
    relaxer._optimize_batcher = _StubBatcher(10.0)
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    def _release(logger: Any = None) -> str:
        _ = logger
        events.append("release")
        return "before -> after"

    classified: list[type[BaseException]] = []

    def _spy(exc: BaseException) -> bool:
        classified.append(type(exc))
        return real_is_oom(exc)

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        _release,
    )
    monkeypatch.setattr("scgo.calculators.torchsim_helpers.is_cuda_oom_error", _spy)

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    results = relaxer.relax_batch([atoms])
    assert [energy for energy, _atoms in results] == [1.0]
    assert events == ["optimize", "release", "optimize"]
    assert classified == [RuntimeError]
    assert relaxer._optimize_batcher.max_memory_scaler == 10.0
    assert relaxer.max_memory_scaler == 10.0


def test_relax_batch_splits_when_the_same_batch_still_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase import Atoms

    warp_oom = RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    atoms = [
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        Atoms("He", positions=[[1.0, 0.0, 0.0]]),
    ]
    relaxer, calls = _relaxer_with_scripted_batch(
        [
            warp_oom,
            warp_oom,
            [(1.0, atoms[0])],
            [(2.0, atoms[1])],
        ]
    )
    inner_once = relaxer._relax_batch_once
    step_counts = iter([4, 7])

    def _once_with_steps(atoms_list: list[Any], *, steps: Any) -> Any:
        out = inner_once(atoms_list, steps=steps)
        relaxer.last_batch_relax_steps = [next(step_counts)] * len(atoms_list)
        return out

    relaxer._relax_batch_once = _once_with_steps
    _silence_oom_release(monkeypatch)

    results = relaxer.relax_batch(atoms)
    assert [energy for energy, _atoms in results] == [1.0, 2.0]
    assert calls == [2, 2, 1, 1]
    assert relaxer.last_batch_relax_steps == [4, 7]


def test_relax_batch_handles_zero_dim_scalar_energy_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0-D scalar ``state.energy`` is reshaped before ``.tolist()``."""
    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(device="cpu", model=_StubModel(), max_steps=1)

    class _ScalarState:
        energy = torch.tensor(-3.25)

        @staticmethod
        def to_atoms() -> list[Atoms]:
            return [Atoms("H", positions=[[0.0, 0.0, 0.0]])]

    class _FakeTS:
        def optimize(self, **_kwargs: Any) -> _ScalarState:
            return _ScalarState()

    relaxer._ts = _FakeTS()  # type: ignore[assignment]
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    out = relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])], steps=1)
    assert len(out) == 1
    assert out[0][0] == pytest.approx(-3.25)


def test_relax_batch_raises_when_one_structure_still_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase import Atoms

    from scgo.exceptions import SCGORuntimeError

    warp_oom = RuntimeError("Failed to allocate 108 bytes on device 'cuda:0'")
    atoms = [Atoms("H", positions=[[0.0, 0.0, 0.0]])]
    relaxer, calls = _relaxer_with_scripted_batch([warp_oom, warp_oom])
    _silence_oom_release(monkeypatch)

    with pytest.raises(SCGORuntimeError, match="one structure"):
        relaxer.relax_batch(atoms)
    assert calls == [1, 1]


def test_relax_batch_does_not_retry_a_non_oom_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase import Atoms

    relaxer, calls = _relaxer_with_scripted_batch(
        [RuntimeError("neighbor list failed")]
    )
    _silence_oom_release(monkeypatch)

    with pytest.raises(RuntimeError, match="neighbor list failed"):
        relaxer.relax_batch([Atoms("H", positions=[[0.0, 0.0, 0.0]])])
    assert calls == [1]


def test_unconverged_max_steps_warnings_and_logs_are_suppressed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TorchSim 0.7.0 max_steps UserWarning and torch_sim.runners warning are silenced."""
    import logging
    import warnings

    import torch
    from ase import Atoms
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    class _SteepModel(ModelInterface):
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_forces = True
            self._compute_stress = False

        def forward(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            pos = state.positions
            e = torch.zeros(state.n_systems, dtype=pos.dtype, device=pos.device)
            e.index_add_(0, state.system_idx, (pos**2).sum(dim=1))
            return {"energy": e, "forces": -2.0 * pos}

    relaxer = TorchSimBatchRelaxer(
        model=_SteepModel(),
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
    import numpy as np
    import torch
    from ase import Atoms
    from torch_sim.models.interface import ModelInterface

    import scgo.calculators.uma_helpers as uma_mod
    import scgo.calculators.upet_helpers as upet_mod
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    eye6 = np.eye(6, dtype=np.float64)

    class _PlainCustomModel(ModelInterface):
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_forces = True
            self._compute_stress = False

        def forward(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            n_sys = state.n_systems
            return {
                "energy": torch.zeros(n_sys, dtype=torch.float64),
                "forces": torch.zeros_like(state.positions),
            }

    # Unknown custom ModelInterface without get_hessian returns None (triggers FD backup)
    rel_plain = TorchSimBatchRelaxer(
        model=_PlainCustomModel(), device="cpu", dtype=torch.float64
    )
    assert rel_plain.get_hessian(atoms) is None

    # Custom ModelInterface with get_hessian returns its analytical matrix
    custom_with_h: Any = _PlainCustomModel()
    custom_with_h.get_hessian = lambda _a: 2.0 * eye6
    rel_custom = TorchSimBatchRelaxer(
        model=custom_with_h, device="cpu", dtype=torch.float64
    )
    h_custom = rel_custom.get_hessian(atoms)
    assert h_custom is not None
    np.testing.assert_allclose(h_custom, 2.0 * eye6)

    # MetatomicModel routes to compute_metatomic_analytical_hessian without reloading
    MetatomicModel = type("MetatomicModel", (_PlainCustomModel,), {})
    monkeypatch.setattr(
        upet_mod,
        "compute_metatomic_analytical_hessian",
        lambda _mm, _a: 3.0 * eye6,
    )
    rel_upet = TorchSimBatchRelaxer(
        model=MetatomicModel(), model_kind="upet", device="cpu", dtype=torch.float64
    )
    h_upet = rel_upet.get_hessian(atoms)
    assert h_upet is not None
    np.testing.assert_allclose(h_upet, 3.0 * eye6)

    # FairChemModel routes to build_uma_hessian_calculator + compute_uma_analytical_hessian
    FairChemModel = type("FairChemModel", (_PlainCustomModel,), {})
    monkeypatch.setattr(
        uma_mod, "build_uma_hessian_calculator", lambda *_a, **_k: "fake_uma_hc"
    )
    monkeypatch.setattr(
        uma_mod,
        "compute_uma_analytical_hessian",
        lambda hc, _a, **_k: 4.0 * eye6 if hc == "fake_uma_hc" else eye6,
    )
    rel_uma = TorchSimBatchRelaxer(
        model=FairChemModel(),
        model_kind="fairchem",
        fairchem_model_name="uma-s-1p2p1",
        fairchem_task_name="oc25",
        device="cpu",
        dtype=torch.float64,
    )
    h_uma = rel_uma.get_hessian(atoms)
    assert h_uma is not None
    np.testing.assert_allclose(h_uma, 4.0 * eye6)

    # SumModel unwrapping + r2SCAN-D3 Hessian addition when dispersion_xc is enabled
    import sys
    from types import ModuleType, SimpleNamespace

    import scgo.calculators.mace_helpers as mace_mod
    import scgo.calculators.torchsim_helpers as ts_helpers
    import scgo.calculators.torchsim_models as ts_models

    class _SumStub(_PlainCustomModel):
        def __init__(self, submodel: Any) -> None:
            super().__init__()
            self.models = [submodel]

    monkeypatch.setattr(ts_helpers, "wrap_model_with_r2scan_d3", _SumStub)
    monkeypatch.setattr(ts_models, "make_r2scan_d3_model", lambda **_k: "fake_d3_model")
    monkeypatch.setattr(
        ts_models,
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
    MaceModel = type("MaceModel", (_PlainCustomModel,), {})
    monkeypatch.setattr(
        mace_mod,
        "MACE",
        lambda **_k: SimpleNamespace(get_hessian=lambda _a: 5.0 * eye6),
    )
    rel_mace = TorchSimBatchRelaxer(
        model=MaceModel(),
        model_kind="mace",
        mace_model_name="mace_matpes_0",
        device="cpu",
        dtype=torch.float64,
    )
    h_mace = rel_mace.get_hessian(atoms)
    assert h_mace is not None
    np.testing.assert_allclose(h_mace, 5.0 * eye6)

    from scgo.calculators import torchsim_models as ts_models

    # Default FairChem & UPET loader helpers trigger compat shims before model init
    fc_mod = ModuleType("torch_sim.models.fairchem")
    fc_mod.FairChemModel = lambda **kw: ("fairchem_loaded", kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_sim.models.fairchem", fc_mod)
    monkeypatch.setattr(uma_mod, "ensure_fairchem_torchsim_pbc_compat", lambda: None)
    assert (
        ts_models.load_default_fairchem_model(
            device="cpu",
            dtype=torch.float32,
            fairchem_model_name="uma-s-1p2",
            fairchem_task_name="oc25",
        )[0]
        == "fairchem_loaded"
    )

    mm_ts_mod = ModuleType("metatomic_torchsim")
    mm_ts_mod.MetatomicModel = lambda atomistic, **kw: ("upet_loaded", atomistic, kw)  # type: ignore[attr-defined]
    upet_pkg = ModuleType("upet")
    upet_pkg.get_upet = lambda **kw: ("atomistic", kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "metatomic_torchsim", mm_ts_mod)
    monkeypatch.setitem(sys.modules, "upet", upet_pkg)
    monkeypatch.setattr(upet_mod, "ensure_metatomic_torchsim_compat", lambda: None)
    assert (
        ts_models.load_default_upet_model(
            device="cpu",
            upet_model_name="pet-mad-s",
            upet_version="1.0.2",
        )[0]
        == "upet_loaded"
    )


def test_sync_device_dtype_from_model_warns_on_explicit_override(
    caplog,
) -> None:
    """F11: overriding an explicit user dtype/device logs a WARNING."""
    import logging

    import torch

    from scgo.calculators import torchsim_helpers as ts_helpers

    class _DummyModel:
        device = torch.device("cpu")
        dtype = torch.float32

    relaxer = ts_helpers.TorchSimBatchRelaxer.__new__(ts_helpers.TorchSimBatchRelaxer)
    relaxer.model = _DummyModel()
    relaxer.model_kind = "mace"
    relaxer.device = torch.device("cpu")
    relaxer.dtype = torch.float64
    relaxer._explicit_device = False
    relaxer._explicit_dtype = True

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        relaxer._sync_device_dtype_from_model()

    assert relaxer.dtype == torch.float32
    assert any("differs from model.dtype" in r.message for r in caplog.records)


def test_non_finite_energy_never_writes_nan_raw_score() -> None:
    """Non-finite energies omit raw_score/potential_energy and mark non_finite_energy."""
    import math

    import numpy as np
    from ase import Atoms
    from ase.calculators.emt import EMT

    from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
    from scgo.calculators.torchsim_helpers import _finalize_torchsim_atoms
    from scgo.metadata.atoms import get_tag

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    out = _finalize_torchsim_atoms(atoms.copy(), atoms, float("nan"))
    assert get_tag(out, "raw_score") is None
    assert get_tag(out, "potential_energy") is None
    assert get_tag(out, "non_finite_energy") is True

    class _NaNCalc(EMT):
        def calculate(
            self,
            atoms: Any = None,
            properties: tuple[str, ...] = ("energy",),
            system_changes: tuple[str, ...] = (),
        ) -> None:
            _ = (properties, system_changes)
            assert atoms is not None
            self.results = {
                "energy": float("nan"),
                "forces": np.zeros((len(atoms), 3)),
            }

    relaxer = AseBatchRelaxer(calculator=_NaNCalc(), force_tol=0.05)
    e, relaxed = relaxer.relax_batch([atoms.copy()], steps=0)[0]
    assert not math.isfinite(e)
    assert get_tag(relaxed, "raw_score") is None
    assert get_tag(relaxed, "non_finite_energy") is True


def test_calibrate_vram_with_meta_does_not_advance_b_accepted_on_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted verification OOM retries must keep b_accepted at b_verified (not unverified b_try)."""
    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_StubModel(),
        target_vram_fraction=0.95,
    )
    gib = 1024**3
    sim_state = {"peak_bytes": 0}

    def _oom_above_two_systems(st: Any) -> dict[str, Any]:
        sim_state["peak_bytes"] = int(0.5 * gib + (st.n_atoms / 100.0) * 0.5 * gib)
        if st.n_atoms > 200:
            raise RuntimeError("CUDA out of memory")
        return {
            "energy": torch.zeros(st.n_systems),
            "forces": torch.zeros((st.n_atoms, 3)),
        }

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_k: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a, **_k: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a, **_k: None)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda *_a, **_k: sim_state["peak_bytes"]
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda *_a, **_k: sim_state["peak_bytes"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *_a, **_k: (80 * gib, 80 * gib),
    )

    systems = [
        Atoms("Cu100", positions=[[float(i), 0.0, 0.0] for i in range(100)])
        for _ in range(200)
    ]
    calibrated, _clamped, _max_single = relaxer._calibrate_vram_with_meta(
        systems,
        _oom_above_two_systems,
        probe_cap=500_000,
        memory_scales_with="n_atoms",
        cutoff=6.0,
    )
    # Only rep_count=1 and rep_count=2 succeeded; all verification b_try probes OOM'd.
    assert calibrated == pytest.approx(200.0)


def test_relax_batch_marks_relax_converged_false_on_non_finite_energy_or_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite energy or positions must mark relax_converged=False even with zero forces."""
    import torch
    from ase import Atoms

    from scgo.metadata.atoms import get_tag

    relaxer = _make_bare_relaxer(device="cpu", force_tol=0.05, max_steps=5)
    a_nan_e = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    a_nan_pos = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    a_ok = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

    bad_pos_atoms = a_nan_pos.copy()
    bad_pos_atoms.positions[0, 0] = float("nan")

    class _FakeState:
        energy = torch.tensor([float("nan"), -1.0, -2.0], dtype=torch.float64)
        forces = torch.zeros((6, 3), dtype=torch.float64)
        system_extras: dict[str, Any] = {}

        def to_atoms(self) -> list[Atoms]:
            return [a_nan_e.copy(), bad_pos_atoms.copy(), a_ok.copy()]

    class _FakeTS:
        @staticmethod
        def generate_force_convergence_fn(**_kwargs: Any) -> Any:
            return None

        def optimize(self, **_kwargs: Any) -> _FakeState:
            return _FakeState()

    relaxer._ts = _FakeTS()
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.build_torchsim_fixatoms_from_ase_batch",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(relaxer, "_uses_metatomic_model", lambda: False)

    out = relaxer._relax_batch_once([a_nan_e, a_nan_pos, a_ok], steps=5)
    assert relaxer.last_batch_converged == [False, False, True]
    assert get_tag(out[0][1], "relax_converged") is False
    assert get_tag(out[0][1], "non_finite_energy") is True
    assert get_tag(out[0][1], "raw_score") is None
    assert get_tag(out[1][1], "relax_converged") is False
    assert get_tag(out[2][1], "relax_converged") is True


def test_normalize_pbc_tensor_broadcasts_0d_and_1x3() -> None:
    import torch

    from scgo.calculators.torch_device import normalize_pbc_tensor

    pbc_0d = normalize_pbc_tensor(torch.tensor(True), n_systems=4, device="cpu")
    assert tuple(pbc_0d.shape) == (4, 3)
    assert bool(pbc_0d.all())

    pbc_1x3 = normalize_pbc_tensor(
        torch.tensor([[True, True, False]]), n_systems=3, device="cpu"
    )
    assert tuple(pbc_1x3.shape) == (3, 3)
    assert torch.equal(pbc_1x3, torch.tensor([[True, True, False]] * 3))


def test_is_mace_like_and_build_torchsim_relaxer_rejects_emt() -> None:
    from ase.calculators.emt import EMT

    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer
    from scgo.exceptions import SCGOValidationError
    from scgo.utils.torchsim_policy import is_mace_like_calculator

    calc = EMT()
    assert is_mace_like_calculator(calc) is False
    with pytest.raises(SCGOValidationError):
        build_torchsim_relaxer(calc, fmax=0.05, max_steps=5, expected_max_atoms=4)


def test_reset_and_reprobe_evicts_extra_batcher_before_vram_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B4: ``_reset_and_reprobe(extra_batcher=...)`` evicts cached states before freeing VRAM."""
    from types import SimpleNamespace

    relaxer = _make_bare_relaxer(device="cpu")
    events: list[str] = []
    extra = SimpleNamespace(
        max_memory_scaler=50.0,
        _scgo_vram_clamped_groups=2,
        _scgo_min_group_scaler=10.0,
        _batched=object(),
        _first_batch=object(),
        _pending=[object()],
    )
    relaxer._get_neb_vram_state().vram_clamped_groups = 3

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
    assert relaxer._get_neb_vram_state().vram_clamped_groups is None
