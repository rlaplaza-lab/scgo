"""Tests for UMA / fairchem calculator wrapper."""

from __future__ import annotations

from typing import Any, cast

import pytest

from tests.calculators.conftest import make_dummy_torchsim_model, patch_module_tree


def test_uma_class_and_registry() -> None:
    from ase.calculators.calculator import Calculator

    from scgo.calculators.uma_helpers import _MISSING_FAIRCHEM_MSG, UMA
    from scgo.utils.run_helpers import get_calculator_class

    assert issubclass(UMA, Calculator)
    assert get_calculator_class("UMA") is UMA
    assert "[upet]" in _MISSING_FAIRCHEM_MSG


def test_get_default_uma_params() -> None:
    from scgo.param_presets import get_default_params

    p = get_default_params("UMA")
    assert p["calculator"] == "UMA"
    assert p["calculator_kwargs"] == {
        "model_name": "uma-s-1p2p1",
        "task_name": "oc25",
    }
    # Declarative preset: no eager model load or attached relaxer at preset time.
    assert p["optimizer_params"]["ga"]["relaxer"] is None


def test_uma_task_rejects_wrong_fine_tune_task() -> None:
    from scgo.calculators.uma_helpers import validate_uma_task
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="omol"):
        validate_uma_task("uma-s-1p2p1-ft-d4rev", "oc25")
    with pytest.raises(SCGOValidationError, match="omat"):
        validate_uma_task("uma-s-1p2p1-ft-r2scan", "omol")
    validate_uma_task("uma-s-1p2p1", "oc25")


def test_r2scan_fine_tune_warns_about_missing_d3(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from scgo.calculators.uma_helpers import validate_uma_task

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.uma_helpers"):
        validate_uma_task("uma-s-1p2p1-ft-r2scan", "omat")
    assert "does not attach DFT-D3" in caplog.text


def test_uma_calculator_stores_resolved_device_and_inference_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``device="cpu"`` and ``inference_settings`` must be forwarded."""
    from scgo.calculators import uma_helpers as uh

    class _FakeInner:
        implemented_properties = ["energy", "forces"]

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeFairChemCalculator:
        @staticmethod
        def from_model_checkpoint(
            model_name: str,
            *,
            task_name: str | None = None,
            inference_settings: Any = "default",
            device: str | None = None,
        ) -> _FakeInner:
            return _FakeInner(
                model_name=model_name,
                task_name=task_name,
                inference_settings=inference_settings,
                device=device,
            )

    patch_module_tree(
        monkeypatch,
        {"fairchem.core": {"FAIRChemCalculator": _FakeFairChemCalculator}},
    )
    monkeypatch.setattr(uh, "ensure_mace_uma_not_both_installed", lambda: None)

    calc = uh.UMA(
        model_name="uma-s-1p2",
        task_name="oc25",
        device="cpu",
        inference_settings="batch",
    )
    assert calc.device == "cpu"
    assert calc.inference_settings == "batch"
    assert calc._inner is not None
    assert calc._inner.kwargs["device"] == "cpu"  # type: ignore[attr-defined]
    assert calc._inner.kwargs["inference_settings"] == "batch"  # type: ignore[attr-defined]


def test_uma_extractor_prefers_calculator_device_and_skips_default_nitro() -> None:
    """Extractor checks ``calculator.device`` first and skips single-system Nitro."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from scgo.calculators import uma_helpers as uh

    class FakeFairChemModel(torch.nn.Module):
        pass

    fairchem_mod = SimpleNamespace(FairChemModel=FakeFairChemModel)
    predictor = SimpleNamespace(device="cuda:0")

    calc_batch: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings="batch",
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        model = uh.try_extract_torchsim_model_from_uma_calculator(calc_batch)
        model2 = uh.try_extract_torchsim_model_from_uma_calculator(calc_batch)

    assert isinstance(model, FakeFairChemModel)
    assert type(model) is type(model2)  # lru_cache prevents per-call subclass leaks
    assert model.predictor is predictor
    assert model.task_name == "oc25"
    assert model._compute_forces is True
    assert model._device == torch.device("cpu")

    calc_missing: Any = SimpleNamespace(_inner=SimpleNamespace())
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert uh.try_extract_torchsim_model_from_uma_calculator(calc_missing) is None

    for bad_settings, inner_settings in (
        ("default", None),
        ("turbo", None),
        (SimpleNamespace(merge_mole=True), None),
        ("batch", SimpleNamespace(merge_mole=True)),
        ("batch", "turbo"),
    ):
        calc_single: Any = SimpleNamespace(
            _inner=SimpleNamespace(
                predictor=predictor,
                task_name="oc25",
                inference_settings=inner_settings,
            ),
            task_name="oc25",
            device="cpu",
            inference_settings=bad_settings,
        )
        with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
            assert (
                uh.try_extract_torchsim_model_from_uma_calculator(calc_single) is None
            )

    # Raw FAIRChemCalculator (no _inner, settings only on predictor.inference_settings).
    for pred_settings in ("default", SimpleNamespace(merge_mole=True)):
        raw_calc: Any = SimpleNamespace(
            predictor=SimpleNamespace(device="cpu", inference_settings=pred_settings),
            task_name="oc25",
            device="cpu",
        )
        assert uh._uses_single_system_uma_inference_settings(raw_calc) is True
        with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
            assert uh.try_extract_torchsim_model_from_uma_calculator(raw_calc) is None

    calc_unmerged_obj: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings=SimpleNamespace(merge_mole=False),
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert isinstance(
            uh.try_extract_torchsim_model_from_uma_calculator(calc_unmerged_obj),
            FakeFairChemModel,
        )


@pytest.mark.requires_uma
def test_fairchem_model_shell_initializes_nn_module() -> None:
    """The FairChemModel shell accepts an ``nn.Module`` predictor without raising."""
    from types import SimpleNamespace

    pytest.importorskip("fairchem.core")
    pytest.importorskip("torch_sim.models.fairchem")
    import torch

    from scgo.calculators import uma_helpers as uh

    predictor = torch.nn.Linear(2, 2)
    calc: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
    )

    model: Any = uh.try_extract_torchsim_model_from_uma_calculator(calc)

    assert model is not None
    assert model.predictor is predictor
    assert model.task_name == "oc25"
    # ``nn.Module.__init__`` ran, so module bookkeeping exists.
    assert "predictor" in dict(model.named_children())


@pytest.mark.requires_uma
def test_fairchem_model_shell_returns_none_on_broken_predictor() -> None:
    """An unusable predictor yields None so TorchSim reloads the checkpoint."""
    from types import SimpleNamespace

    pytest.importorskip("fairchem.core")
    pytest.importorskip("torch_sim.models.fairchem")

    from scgo.calculators import uma_helpers as uh

    predictor = SimpleNamespace(device="not-a-real-device")
    calc: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
    )

    assert uh.try_extract_torchsim_model_from_uma_calculator(calc) is None


def test_fairchem_relaxer_populates_omol_spin_and_explicit_charge_spin() -> None:
    """FairChem SimState prep must default omol spin=1 and forward atoms.info charge/spin."""
    import torch
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    omol_relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=make_dummy_torchsim_model(
            dtype=torch.float32,
            cls_name="_DummyFairChem",
            extra_attrs={"task_name": "omol"},
        ),
        model_kind="fairchem",
        fairchem_model_name="uma-s-1p2p1-ft-d4rev",
        fairchem_task_name="omol",
    )
    m0 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    m1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    m1.info["charge"] = 1
    m1.info["spin"] = 2
    _, state = omol_relaxer._prepare_batch_atoms([m0, m1])
    assert state.has_extras("charge")
    assert state.has_extras("spin")
    assert state.charge.tolist() == [0, 1]
    assert state.spin.tolist() == [1, 2]

    oc25_relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=make_dummy_torchsim_model(
            dtype=torch.float32,
            cls_name="_DummyFairChem",
            extra_attrs={"task_name": "oc25"},
        ),
        model_kind="fairchem",
        fairchem_model_name="uma-s-1p2p1",
        fairchem_task_name="oc25",
    )
    _, plain_in = oc25_relaxer._prepare_batch_atoms([m0])
    assert isinstance(plain_in, list)
    _, charged_state = oc25_relaxer._prepare_batch_atoms([m0, m1])
    assert charged_state.charge.tolist() == [0, 1]
    assert charged_state.spin.tolist() == [0, 2]

    # SumModel-wrapped FairChem model still resolves base model's task_name='omol'.
    from torch_sim.models.interface import SumModel

    sum_omol_relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=SumModel(
            make_dummy_torchsim_model(
                dtype=torch.float32,
                cls_name="FairChemModel",
                extra_attrs={"task_name": "omol"},
            ),
            make_dummy_torchsim_model(dtype=torch.float32),
        ),
        model_kind="fairchem",
    )
    _, sum_state = sum_omol_relaxer._prepare_batch_atoms([m0])
    assert sum_state.charge.tolist() == [0]
    assert sum_state.spin.tolist() == [1]


def test_uma_hessian_helpers_dtype_task_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UMA analytical Hessian helpers validate dtype/task, symmetrize, and clear autograd buffers."""
    from enum import Enum
    from types import SimpleNamespace

    import numpy as np
    import torch
    from ase import Atoms
    from ase.constraints import FixAtoms

    from scgo.calculators import uma_helpers as uh
    from scgo.calculators.torch_device import normalize_torch_dtype_name
    from scgo.exceptions import SCGOConfigurationError, SCGOValidationError

    class _TaskEnum(Enum):
        OMOL = "omol"

    assert normalize_torch_dtype_name("float32", label="UMA Hessian") == "float32"
    assert normalize_torch_dtype_name("torch.float64", label="UMA Hessian") == "float64"
    with pytest.raises(SCGOValidationError, match="Unsupported UMA Hessian dtype"):
        normalize_torch_dtype_name("bfloat16", label="UMA Hessian")

    assert uh._resolve_uma_hessian_task("uma-s-1p2p1", None) == "oc25"
    assert uh._resolve_uma_hessian_task("uma-s-1p2p1-ft-d4rev", None) == "omol"
    assert uh._resolve_uma_hessian_task("uma-s-1p2p1", _TaskEnum.OMOL) == "omol"

    lin = torch.nn.Linear(2, 2)
    lin.weight.grad = torch.ones_like(lin.weight)
    raw = np.arange(36, dtype=np.float64).reshape(6, 6)

    class _FakeHessCalc:
        def __init__(self) -> None:
            self.atoms: Atoms | None = None
            self.results: dict[str, Any] = {"hessian": raw}
            self.predictor = SimpleNamespace(model=lin)
            self.seen_constraints: list[object] = []
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1
            self.atoms = None
            self.results = {}

        def get_property(self, prop: str, atoms: Atoms) -> np.ndarray:
            assert prop == "hessian"
            self.atoms = atoms
            self.seen_constraints = list(atoms.constraints)
            return raw

    fake_hc = _FakeHessCalc()
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    h2.set_constraint(FixAtoms(indices=[0]))
    h_sym = uh.compute_uma_analytical_hessian(fake_hc, h2, device="cpu")
    assert h_sym.shape == (6, 6)
    assert fake_hc.seen_constraints == []
    np.testing.assert_allclose(h_sym, 0.5 * (raw + raw.T))
    assert fake_hc.results == {}
    assert lin.weight.grad is None
    assert uh.compute_uma_analytical_hessian(fake_hc, Atoms(), device="cpu").shape == (
        0,
        0,
    )

    shell = uh.UMA.__new__(uh.UMA)
    shell.atoms = None
    shell.model_name = "uma-s-1p2p1"
    shell.task_name = "oc25"
    shell.device = "cpu"
    shell._inner = cast(Any, SimpleNamespace(task_name="oc25"))
    shell._hessian_calc = None
    with pytest.raises(SCGOConfigurationError, match="Atoms object must be provided"):
        shell.get_hessian()
    assert shell.get_hessian(Atoms()).shape == (0, 0)

    built_dtypes: list[str] = []

    def _fake_build_hess_calc(*_a: Any, dtype: str = "float32", **_k: Any) -> Any:
        built_dtypes.append(dtype)
        return fake_hc

    monkeypatch.setattr(uh, "build_uma_hessian_calculator", _fake_build_hess_calc)
    out1 = shell.get_hessian(h2, dtype="float64")
    out2 = shell.get_hessian(h2, dtype="float64")
    assert built_dtypes == ["float64"]
    np.testing.assert_allclose(out1, out2)

    # Switching dtype evicts prior cached Hessian calculator (capped to 1 dtype).
    release_calls: list[Any] = []

    def _fake_release_gpu_memory(**kw: Any) -> str:
        release_calls.append((shell._hessian_calc, kw))
        return ""

    monkeypatch.setattr(uh, "release_gpu_memory", _fake_release_gpu_memory)
    shell.get_hessian(h2, dtype="float32")
    assert built_dtypes == ["float64", "float32"]
    assert shell._hessian_calc == ("float32", fake_hc)
    # Cache was cleared before releasing GPU memory and loading the new dtype.
    assert release_calls == [(None, {"device": "cpu"})]

    # reset() clears stale .atoms/.results on cached Hessian calc WITHOUT dropping it.
    fake_hc.atoms = h2
    fake_hc.results = {"stale": 1}
    resets_before = fake_hc.reset_calls
    shell._inner = None
    shell.reset()
    assert shell._hessian_calc == ("float32", fake_hc)
    assert fake_hc.reset_calls == resets_before + 1
    assert fake_hc.atoms is None
    assert fake_hc.results == {}
    # Subsequent call reuses the cached Hessian calculator without rebuilding.
    shell.get_hessian(h2, dtype="float32")
    assert built_dtypes == ["float64", "float32"]

    # Verify real build_uma_hessian_calculator InferenceSettings & missing-dep error.
    import sys

    monkeypatch.undo()
    with pytest.MonkeyPatch.context() as mp_missing:
        mp_missing.setitem(sys.modules, "fairchem.core", None)
        with pytest.raises(
            SCGOConfigurationError, match="fairchem-core is not installed"
        ):
            uh.build_uma_hessian_calculator()

    with pytest.MonkeyPatch.context() as mp_stub:
        patch_module_tree(
            mp_stub,
            {
                "fairchem.core": {
                    "FAIRChemCalculator": SimpleNamespace(
                        from_model_checkpoint=lambda model_name, **kw: SimpleNamespace(
                            model_name=model_name, **kw
                        )
                    )
                },
                "fairchem.core.units.mlip_unit.api.inference": {
                    "InferenceSettings": lambda **kw: SimpleNamespace(**kw)
                },
            },
        )
        built_hc = uh.build_uma_hessian_calculator(
            "uma-s-1p2p1", task_name="oc25", device="cpu", dtype="float64"
        )
        cfg = built_hc.inference_settings
        assert cfg.tf32 is False
        assert cfg.nitro is False
        assert cfg.merge_mole is False
        assert cfg.hessian_vmap is False
        assert cfg.predict_untrained_hessian == {"oc25"}
        assert cfg.base_precision_dtype == torch.float64


def test_borrowed_fairchem_model_forward_delegates_and_casts_float64() -> None:
    """``_BorrowedFairChemModel.forward`` delegates to ``FairChemModel.forward`` and casts to float64."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators import uma_helpers as uh
    from scgo.exceptions import SCGOConfigurationError

    super_calls: list[str] = []

    class _FakeFairChemModel(torch.nn.Module):
        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (state, kwargs)
            super_calls.append("super_forward")
            return {
                "energy": torch.tensor([1.0], dtype=torch.float32),
                "forces": torch.zeros((1, 3), dtype=torch.float32),
            }

    fake_state = SimpleNamespace(n_systems=1)
    cls = uh._borrowed_fairchem_model_cls(_FakeFairChemModel)
    model = cls(
        predictor=SimpleNamespace(), task_name="oc25", device=torch.device("cpu")
    )
    out = model.forward(fake_state)
    assert super_calls == ["super_forward"]
    assert out["energy"].dtype == torch.float64
    assert out["forces"].dtype == torch.float64
    assert float(out["energy"].item()) == pytest.approx(1.0)

    class _NoForwardFairChemModel(torch.nn.Module):
        pass

    cls_no_fwd = uh._borrowed_fairchem_model_cls(_NoForwardFairChemModel)
    m_no_fwd = cls_no_fwd(
        predictor=SimpleNamespace(), task_name="oc25", device=torch.device("cpu")
    )
    with pytest.raises(SCGOConfigurationError, match="fairchem-core>=2.27.0"):
        m_no_fwd.forward(fake_state)
