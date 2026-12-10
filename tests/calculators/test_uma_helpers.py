"""Tests for UMA / fairchem calculator wrapper."""

from __future__ import annotations

import pytest


def test_uma_class_is_ase_calculator():
    from ase.calculators.calculator import Calculator

    from scgo.calculators.uma_helpers import UMA

    assert issubclass(UMA, Calculator)


def test_get_calculator_class_uma():
    from scgo.utils.run_helpers import get_calculator_class

    cls = get_calculator_class("UMA")
    assert cls.__name__ == "UMA"


def test_get_default_uma_params(monkeypatch):
    pytest.importorskip("fairchem.core")
    pytest.importorskip("torch_sim")
    import torch

    from scgo.calculators import torchsim_helpers as th
    from scgo.param_presets import get_default_uma_params

    loaded: dict[str, object] = {}

    def _fake_fairchem_loader(**kwargs):
        loaded.update(kwargs)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(th, "_load_default_fairchem_model", _fake_fairchem_loader)

    p = get_default_uma_params()
    assert p["calculator"] == "UMA"
    assert p["calculator_kwargs"] == {
        "model_name": "uma-s-1p2p1",
        "task_name": "oc25",
    }
    assert loaded["fairchem_model_name"] == "uma-s-1p2p1"
    assert loaded["fairchem_task_name"] == "oc25"
    relaxer = p["optimizer_params"]["ga"]["relaxer"]
    assert isinstance(relaxer, th.TorchSimBatchRelaxer)
    assert relaxer.model_kind == "fairchem"
    assert relaxer.fairchem_model_name == "uma-s-1p2p1"
    assert relaxer.fairchem_task_name == "oc25"
    assert relaxer.max_steps is None


def test_get_ts_search_params_uma_default_torchsim_flags():
    pytest.importorskip("fairchem.core")
    from scgo.param_presets import get_ts_search_params

    ts = get_ts_search_params(
        calculator="UMA",
        calculator_kwargs={"model_name": "uma-s-1p2", "task_name": "oc25"},
        system_type="gas_cluster",
    )
    assert ts["calculator"] == "UMA"
    assert ts["use_torchsim"] is True
    assert ts["use_parallel_neb"] is True


def test_uma_task_rejects_wrong_fine_tune_task():
    from scgo.calculators.uma_helpers import validate_uma_task
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="omol"):
        validate_uma_task("uma-s-1p2p1-ft-d4rev", "oc25")
    with pytest.raises(SCGOValidationError, match="omat"):
        validate_uma_task("uma-s-1p2p1-ft-r2scan", "omol")
    validate_uma_task("uma-s-1p2p1", "oc25")


def test_r2scan_fine_tune_warns_about_missing_d3(caplog):
    import logging

    from scgo.calculators.uma_helpers import validate_uma_task

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.uma_helpers"):
        validate_uma_task("uma-s-1p2p1-ft-r2scan", "omat")
    assert "does not attach DFT-D3" in caplog.text


def test_uma_calculator_stores_resolved_device_and_inference_settings(monkeypatch):
    """K6: explicit ``device="cpu"`` and ``inference_settings`` must be forwarded."""
    fairchem_core = pytest.importorskip("fairchem.core")

    from scgo.calculators import uma_helpers as uh

    class _FakeInner:
        implemented_properties = ["energy", "forces"]

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeFairChemCalculator:
        @staticmethod
        def from_model_checkpoint(
            model_name,
            *,
            task_name=None,
            inference_settings="default",
            device=None,
        ):
            return _FakeInner(
                model_name=model_name,
                task_name=task_name,
                inference_settings=inference_settings,
                device=device,
            )

    monkeypatch.setattr(uh, "ensure_mace_uma_not_both_installed", lambda: None)
    monkeypatch.setattr(
        fairchem_core, "FAIRChemCalculator", _FakeFairChemCalculator, raising=False
    )

    calc = uh.UMA(
        model_name="uma-s-1p2",
        task_name="oc25",
        device="cpu",
        inference_settings="batch",
    )
    assert calc.device == "cpu"
    assert calc.inference_settings == "batch"
    assert calc._inner is not None
    assert calc._inner.kwargs["device"] == "cpu"
    assert calc._inner.kwargs["inference_settings"] == "batch"


def test_uma_extractor_prefers_calculator_device_and_skips_default_nitro():
    """Extractor checks ``calculator.device`` first and skips single-system Nitro."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from scgo.calculators import uma_helpers as uh

    class FakeFairChemModel(torch.nn.Module):
        pass

    fairchem_mod = SimpleNamespace(FairChemModel=FakeFairChemModel)
    predictor = SimpleNamespace(device="cuda:0")

    calc_batch = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings="batch",
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        model = uh.try_extract_torchsim_model_from_uma_calculator(calc_batch)

    assert isinstance(model, FakeFairChemModel)
    assert model._device == torch.device("cpu")

    calc_default = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings="default",
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert uh.try_extract_torchsim_model_from_uma_calculator(calc_default) is None

    calc_merged_mole = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings=SimpleNamespace(merge_mole=True),
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert (
            uh.try_extract_torchsim_model_from_uma_calculator(calc_merged_mole) is None
        )

    calc_unmerged_obj = SimpleNamespace(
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
def test_fairchem_model_shell_initializes_nn_module():
    """K7: the shell must accept an ``nn.Module`` predictor without raising."""
    from types import SimpleNamespace

    pytest.importorskip("fairchem.core")
    pytest.importorskip("torch_sim.models.fairchem")
    import torch

    from scgo.calculators import uma_helpers as uh

    predictor = torch.nn.Linear(2, 2)
    calc = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
    )

    model = uh.try_extract_torchsim_model_from_uma_calculator(calc)

    assert model is not None
    assert model.predictor is predictor
    assert model.task_name == "oc25"
    # ``nn.Module.__init__`` ran, so module bookkeeping exists.
    assert "predictor" in dict(model.named_children())


@pytest.mark.requires_uma
def test_fairchem_model_shell_returns_none_on_broken_predictor():
    """K7: an unusable predictor yields None (TorchSim reloads the checkpoint)."""
    from types import SimpleNamespace

    pytest.importorskip("fairchem.core")
    pytest.importorskip("torch_sim.models.fairchem")

    from scgo.calculators import uma_helpers as uh

    predictor = SimpleNamespace(device="not-a-real-device")
    calc = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
    )

    assert uh.try_extract_torchsim_model_from_uma_calculator(calc) is None


def test_fairchem_relaxer_populates_omol_spin_and_explicit_charge_spin():
    """FairChem SimState prep must default omol spin=1 and forward atoms.info charge/spin."""
    pytest.importorskip("torch_sim")
    import torch
    from ase import Atoms
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    class _DummyFairChem(ModelInterface):
        def __init__(self, task_name: str) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float32
            self._compute_stress = False
            self._compute_forces = True
            self.task_name = task_name

        def forward(self, state, **kwargs):  # noqa: ANN001
            del state, kwargs
            return {}

    omol_relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_DummyFairChem("omol"),
        model_kind="fairchem",
        fairchem_model_name="uma-s-1p2p1-ft-d4rev",
        fairchem_task_name="omol",
    )
    m0 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    m1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    m1.info["charge"] = 1
    m1.info["spin"] = 2
    _, _, state = omol_relaxer._prepare_batch_atoms([m0, m1])
    assert state.has_extras("charge")
    assert state.has_extras("spin")
    assert state.charge.tolist() == [0, 1]
    assert state.spin.tolist() == [1, 2]

    oc25_relaxer = TorchSimBatchRelaxer(
        device="cpu",
        model=_DummyFairChem("oc25"),
        model_kind="fairchem",
        fairchem_model_name="uma-s-1p2p1",
        fairchem_task_name="oc25",
    )
    _, _, plain_in = oc25_relaxer._prepare_batch_atoms([m0])
    assert isinstance(plain_in, list)
    _, _, charged_state = oc25_relaxer._prepare_batch_atoms([m0, m1])
    assert charged_state.charge.tolist() == [0, 1]
    assert charged_state.spin.tolist() == [0, 2]
