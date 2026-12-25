"""Tests for UMA / fairchem calculator wrapper."""

from __future__ import annotations

from typing import Any, cast

import pytest


def test_uma_class_and_registry() -> None:
    from ase.calculators.calculator import Calculator

    from scgo.calculators.uma_helpers import _MISSING_FAIRCHEM_MSG, UMA
    from scgo.utils.run_helpers import get_calculator_class

    assert issubclass(UMA, Calculator)
    assert get_calculator_class("UMA") is UMA
    assert "[upet]" in _MISSING_FAIRCHEM_MSG


@pytest.mark.requires_uma
def test_get_default_uma_params(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fairchem.core")
    import torch

    from scgo.calculators import torchsim_helpers as th
    from scgo.calculators import torchsim_models as tm
    from scgo.param_presets import get_default_uma_params

    loaded: dict[str, object] = {}

    def _fake_fairchem_loader(**kwargs: Any) -> Any:
        loaded.update(kwargs)
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(tm, "load_default_fairchem_model", _fake_fairchem_loader)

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


@pytest.mark.requires_uma
def test_get_ts_search_params_uma_default_torchsim_flags() -> None:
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
    import sys
    from types import ModuleType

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

    fake_fc = ModuleType("fairchem")
    fake_fc_core = ModuleType("fairchem.core")
    fake_fc_core.FAIRChemCalculator = _FakeFairChemCalculator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fairchem", fake_fc)
    monkeypatch.setitem(sys.modules, "fairchem.core", fake_fc_core)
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

    calc_default: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings="default",
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert uh.try_extract_torchsim_model_from_uma_calculator(calc_default) is None

    calc_merged_mole: Any = SimpleNamespace(
        _inner=SimpleNamespace(predictor=predictor, task_name="oc25"),
        task_name="oc25",
        device="cpu",
        inference_settings=SimpleNamespace(merge_mole=True),
    )
    with patch.dict("sys.modules", {"torch_sim.models.fairchem": fairchem_mod}):
        assert (
            uh.try_extract_torchsim_model_from_uma_calculator(calc_merged_mole) is None
        )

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

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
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
    _, state = omol_relaxer._prepare_batch_atoms([m0, m1])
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
    _, plain_in = oc25_relaxer._prepare_batch_atoms([m0])
    assert isinstance(plain_in, list)
    _, charged_state = oc25_relaxer._prepare_batch_atoms([m0, m1])
    assert charged_state.charge.tolist() == [0, 1]
    assert charged_state.spin.tolist() == [0, 2]


def test_ensure_fairchem_torchsim_pbc_compat_handles_2d_mixed_pbc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compat patch handles TorchSim 0.7.0 (n_systems, 3) SimState.pbc including mixed PBC."""
    import sys
    from types import ModuleType

    import torch
    import torch_sim as ts
    from ase import Atoms

    from scgo.calculators.uma_helpers import ensure_fairchem_torchsim_pbc_compat

    fake_fti: Any = ModuleType("fairchem.core.calculate.torchsim_interface")

    class _FakeAtomicData:
        def __init__(self, data: dict[str, Any]) -> None:
            self.data = data
            self.batch_stats: tuple[Any, ...] | None = None

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> _FakeAtomicData:
            return cls(dict(data))

        def __cat_dim__(self, key: str, _value: object) -> int:
            return -1 if "index" in key else 0

        def assign_batch_stats(
            self, slices: Any, cumsum: Any, cat_dims: Any, natoms_list: Any
        ) -> None:
            self.batch_stats = (slices, cumsum, cat_dims, natoms_list)

        def contiguous(self) -> _FakeAtomicData:
            return self

    def _legacy_simstate_to_atomicdata_batch(
        sim_state: Any, task_name: Any = None, target_dtype: Any = torch.float32
    ) -> Any:
        # Legacy fairchem-core <= 2.26 behaviour that crashes on 2D pbc.
        _ = (task_name, target_dtype)
        pbc = sim_state.pbc.unsqueeze(0).expand(sim_state.n_systems, 3)
        return pbc

    fake_fti.__dict__.update(
        _simstate_to_atomicdata_batch=_legacy_simstate_to_atomicdata_batch,
        AtomicData=_FakeAtomicData,
        pbc_wrap_batched=ts.transforms.pbc_wrap_batched,
    )

    fake_fc = ModuleType("fairchem")
    fake_fc_core = ModuleType("fairchem.core")
    fake_fc_calc = ModuleType("fairchem.core.calculate")
    fake_fc_calc.__dict__["torchsim_interface"] = fake_fti
    monkeypatch.setitem(sys.modules, "fairchem", fake_fc)
    monkeypatch.setitem(sys.modules, "fairchem.core", fake_fc_core)
    monkeypatch.setitem(sys.modules, "fairchem.core.calculate", fake_fc_calc)
    monkeypatch.setitem(
        sys.modules, "fairchem.core.calculate.torchsim_interface", fake_fti
    )

    assert ensure_fairchem_torchsim_pbc_compat() is True
    # Second call is idempotent.
    assert ensure_fairchem_torchsim_pbc_compat() is True

    gas = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10], pbc=False)
    slab = Atoms(
        "H2",
        positions=[[10.4, 0.0, 22.0], [0.5, 0.0, 2.0]],
        cell=[10, 10, 20],
        pbc=(True, True, False),
    )
    state = ts.initialize_state([gas, slab], torch.device("cpu"), torch.float32)
    batch = fake_fti._simstate_to_atomicdata_batch(state, "oc25", torch.float32)
    assert isinstance(batch, _FakeAtomicData)
    assert batch.batch_stats is not None
    assert batch.data["pbc"].tolist() == [
        [False, False, False],
        [True, True, False],
    ]
    assert batch.data["dataset"] == ["oc25", "oc25"]
    # Gas system untouched; slab periodic x wrapped (10.4 -> 0.4) while non-periodic z stays 22.0.
    assert torch.allclose(batch.data["pos"][:2], state.positions[:2])
    assert torch.allclose(
        batch.data["pos"][2],
        torch.tensor([0.4, 0.0, 22.0], dtype=torch.float32),
        atol=1e-5,
    )

    # Also cover cell=None + 1D pbc fallback and already-patched upstream no-op.
    from types import SimpleNamespace

    state_1d = SimpleNamespace(
        positions=torch.zeros((2, 3), dtype=torch.float32),
        atomic_numbers=torch.tensor([1, 1]),
        system_idx=torch.tensor([0, 1]),
        n_systems=2,
        cell=None,
        pbc=torch.tensor([False, False, False]),
        has_extras=lambda _k: False,
    )
    batch_1d = fake_fti._simstate_to_atomicdata_batch(state_1d, None, torch.float32)
    assert batch_1d.data["cell"].shape == (2, 3, 3)

    fake_fti.__dict__.pop("_scgo_pbc_070_patched", None)
    fake_fti.__dict__["_simstate_to_atomicdata_batch"] = lambda s: s
    assert ensure_fairchem_torchsim_pbc_compat() is False

    # Real installed fairchem-core < 2.27 fails OPEN to patching on TypeError/AttributeError.
    fake_fti.__file__ = (
        "/fake/site-packages/fairchem/core/calculate/torchsim_interface.py"
    )
    monkeypatch.setattr(
        "scgo.calculators.uma_helpers.package_version_at_least",
        lambda dist, _min: False if dist == "fairchem-core" else None,
    )
    assert ensure_fairchem_torchsim_pbc_compat() is True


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
            self.results = {"hessian": raw}
            self.predictor = SimpleNamespace(model=lin)
            self.seen_constraints: list[object] = []

        def get_property(self, prop: str, atoms: Atoms) -> np.ndarray:
            assert prop == "hessian"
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
    shell.get_hessian(h2, dtype="float32")
    assert built_dtypes == ["float64", "float32"]
    assert shell._hessian_calc == ("float32", fake_hc)

    # reset() clears cached Hessian calculator.
    shell._inner = None
    shell.reset()
    assert shell._hessian_calc is None

    # Verify real build_uma_hessian_calculator InferenceSettings & missing-dep error.
    import sys
    from types import ModuleType

    monkeypatch.undo()
    with pytest.MonkeyPatch.context() as mp_missing:
        mp_missing.setitem(sys.modules, "fairchem.core", None)
        with pytest.raises(
            SCGOConfigurationError, match="fairchem-core is not installed"
        ):
            uh.build_uma_hessian_calculator()

    with pytest.MonkeyPatch.context() as mp_stub:
        fc_root = ModuleType("fairchem")
        fc_core = ModuleType("fairchem.core")
        fc_units = ModuleType("fairchem.core.units")
        fc_mlip = ModuleType("fairchem.core.units.mlip_unit")
        fc_api = ModuleType("fairchem.core.units.mlip_unit.api")
        fc_inf = ModuleType("fairchem.core.units.mlip_unit.api.inference")
        fc_inf.InferenceSettings = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
        fc_core.FAIRChemCalculator = SimpleNamespace(  # type: ignore[attr-defined]
            from_model_checkpoint=lambda model_name, **kw: SimpleNamespace(
                model_name=model_name, **kw
            )
        )
        for name, mod in (
            ("fairchem", fc_root),
            ("fairchem.core", fc_core),
            ("fairchem.core.units", fc_units),
            ("fairchem.core.units.mlip_unit", fc_mlip),
            ("fairchem.core.units.mlip_unit.api", fc_api),
            ("fairchem.core.units.mlip_unit.api.inference", fc_inf),
        ):
            mp_stub.setitem(sys.modules, name, mod)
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
