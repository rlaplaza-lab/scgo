"""DFT-D3(BJ) wiring for the MatPES r²SCAN MACE default."""

from __future__ import annotations

from typing import Any

import pytest

from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    R2SCAN_D3BJ_A1,
    R2SCAN_D3BJ_A2,
    R2SCAN_D3BJ_S6,
    R2SCAN_D3BJ_S8,
    R2SCAN_DISPERSION_XC,
    resolve_mace_dispersion_xc,
    resolve_relaxer_dispersion_xc,
)
from scgo.exceptions import SCGOValidationError
from tests.calculators.conftest import (
    make_dummy_torchsim_model,
    patch_release_gpu_memory,
)


@pytest.mark.parametrize(
    ("model_name", "dispersion_xc", "expected"),
    [
        (MATPES_R2SCAN_MODEL, DISPERSION_UNSET, R2SCAN_DISPERSION_XC),
        ("mace_mp_small", DISPERSION_UNSET, None),
        ("mace_off_small", DISPERSION_UNSET, None),
        (MATPES_R2SCAN_MODEL, None, None),
    ],
)
def test_resolve_mace_dispersion_xc(model_name, dispersion_xc, expected):
    assert resolve_mace_dispersion_xc(model_name, dispersion_xc) == expected


def test_r2scan_dispersion_rejected_for_other_mace_models():
    with pytest.raises(SCGOValidationError, match="mace_matpes_0"):
        resolve_mace_dispersion_xc("mace_mp_small", R2SCAN_DISPERSION_XC)


@pytest.mark.parametrize(
    ("model_kind", "mace_model_name", "supplied_model", "expected"),
    [
        ("mace", MATPES_R2SCAN_MODEL, True, None),
        ("mace", MATPES_R2SCAN_MODEL, False, R2SCAN_DISPERSION_XC),
        ("mace", "mace_mp_small", False, None),
        ("fairchem", MATPES_R2SCAN_MODEL, False, None),
    ],
)
def test_resolve_relaxer_dispersion_xc(
    model_kind, mace_model_name, supplied_model, expected
):
    assert (
        resolve_relaxer_dispersion_xc(
            model_kind=model_kind,
            mace_model_name=mace_model_name,
            dispersion_xc=DISPERSION_UNSET,
            supplied_model=supplied_model,
        )
        == expected
    )


def test_ts_runner_copies_default_mace_dispersion(monkeypatch):
    from scgo.param_presets import get_ts_search_params
    from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs

    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )
    ts = get_ts_search_params(system_type="gas_cluster")
    kw = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kw["torchsim_params"]["dispersion_xc"] == R2SCAN_DISPERSION_XC


def test_non_string_dispersion_xc_raises_validation_error():
    with pytest.raises(SCGOValidationError, match="string or None"):
        resolve_mace_dispersion_xc(MATPES_R2SCAN_MODEL, 123)  # type: ignore[arg-type]
    with pytest.raises(SCGOValidationError, match="string or None"):
        resolve_relaxer_dispersion_xc(
            model_kind="mace",
            mace_model_name=MATPES_R2SCAN_MODEL,
            dispersion_xc=123,  # type: ignore[arg-type]
            supplied_model=False,
        )


def test_clear_d3_parameter_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import SimpleNamespace

    import numpy as np

    from scgo.calculators import dispersion as disp

    loads = 0
    real_load = np.load

    def _counting_load(*args, **kwargs):
        nonlocal loads
        loads += 1
        return real_load(*args, **kwargs)

    fake_d3_mod = SimpleNamespace(D3Parameters=lambda **kw: kw)
    disp.clear_d3_parameter_cache()
    monkeypatch.setattr(np, "load", _counting_load)
    monkeypatch.setitem(
        sys.modules, "nvalchemiops.torch.interactions.dispersion", fake_d3_mod
    )
    try:
        p1 = disp._r2scan_d3_parameters(device="cpu", dtype="float64")
        p2 = disp._r2scan_d3_parameters(device="cpu", dtype="float64")
        assert p1 is p2
        assert loads == 1
        disp.clear_d3_parameter_cache()
        assert disp._d3_parameter_cache == {}
        p3 = disp._r2scan_d3_parameters(device="cpu", dtype="float64")
        assert p3 is not p1
        assert loads == 2
    finally:
        disp.clear_d3_parameter_cache()


@pytest.mark.requires_mace
def test_r2scan_d3_model_uses_simple_dftd3_coefficients():
    from scgo.calculators.dispersion import make_r2scan_d3_model

    model = make_r2scan_d3_model(device="cpu", dtype="float64", compute_stress=False)
    assert model.a1 == pytest.approx(R2SCAN_D3BJ_A1)
    assert model.a2 == pytest.approx(R2SCAN_D3BJ_A2)
    assert model.s8 == pytest.approx(R2SCAN_D3BJ_S8)
    assert model.s6 == pytest.approx(R2SCAN_D3BJ_S6)
    assert model.compute_stress is False
    assert model.compute_forces is True


def test_dftd3_reference_tables_match_grimme_radii():
    import numpy as np

    from scgo.calculators.dispersion import _D3_REFERENCE_NPZ

    with np.load(_D3_REFERENCE_NPZ) as loaded:
        rcov = np.array(loaded["rcov"])
        c6ab = np.array(loaded["c6ab"])
    assert rcov.shape == (95,)
    assert c6ab.shape == (95, 95, 5, 5)
    assert rcov[1] == pytest.approx(0.80628308, rel=1e-5)
    assert c6ab[18, 18].max() == pytest.approx(64.6462, rel=1e-4)


@pytest.mark.requires_mace
def test_r2scan_d3_attracts_a_separated_pair():
    import numpy as np
    from ase import Atoms

    from scgo.calculators.dispersion import (
        make_r2scan_d3_model,
        r2scan_d3_energy_forces,
        r2scan_d3_hessian,
    )

    atoms = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], pbc=False)
    model = make_r2scan_d3_model(device="cpu", dtype="float64", compute_stress=False)
    energy, forces = r2scan_d3_energy_forces(atoms, model)
    assert energy == pytest.approx(-0.00400789, rel=1e-4)
    assert forces.shape == (2, 3)
    assert forces[0, :2] == pytest.approx(0.0)
    assert forces[0, 2] == pytest.approx(0.00186845, rel=1e-4)
    assert forces[1] == pytest.approx(-forces[0])

    assert r2scan_d3_hessian(Atoms(), model).shape == (0, 0)
    h_d3 = r2scan_d3_hessian(atoms, model, delta=1e-4, chunk_size=3)
    assert h_d3.shape == (6, 6)
    np.testing.assert_allclose(h_d3, h_d3.T, atol=1e-12)
    ap = atoms.copy()
    ap.positions[1, 2] += 1e-4
    am = atoms.copy()
    am.positions[1, 2] -= 1e-4
    _, fp = r2scan_d3_energy_forces(ap, model)
    _, fm = r2scan_d3_energy_forces(am, model)
    np.testing.assert_allclose(h_d3[:, 5], (fm - fp).ravel() / 2e-4, atol=1e-7)


def test_non_matpes_relaxer_rejects_r2scan_before_loading_weights():
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    with pytest.raises(SCGOValidationError, match="mace_matpes_0"):
        TorchSimBatchRelaxer(
            device="cpu",
            mace_model_name="mace_mp_small",
            dispersion_xc=R2SCAN_DISPERSION_XC,
        )


@pytest.mark.requires_mace
def test_explicit_r2scan_wraps_a_caller_supplied_model():
    import torch
    from torch_sim.models.interface import SumModel

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    wrapped = TorchSimBatchRelaxer(
        device="cpu",
        model=make_dummy_torchsim_model(dtype=torch.float32),
        mace_model_name=MATPES_R2SCAN_MODEL,
        dispersion_xc=R2SCAN_DISPERSION_XC,
        max_steps=1,
    )
    assert isinstance(wrapped.model, SumModel)
    assert wrapped.dispersion_xc == R2SCAN_DISPERSION_XC


def test_mace_calculate_augments_cached_results_for_any_property_call_order():
    """Calling get_forces() before get_potential_energy() (or vice versa) must include D3 on both."""
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes

    from scgo.calculators.mace_helpers import MACE

    class _FakeInnerMACE(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(
            self,
            atoms=None,
            properties=None,
            system_changes=all_changes,
        ) -> None:
            super().calculate(atoms, properties, system_changes)
            # Like real MACECalculator, forward+backward populates both energy and forces
            # even when ASE only requested ["forces"] or ["energy"].
            self.results = {
                "energy": -10.0,
                "free_energy": -10.0,
                "forces": np.ones((len(self.atoms), 3), dtype=np.float64),
            }

    d3_e = -0.25
    d3_f = np.full((2, 3), 0.125, dtype=np.float64)

    def _make_stub_mace() -> MACE:
        calc = MACE.__new__(MACE)
        Calculator.__init__(calc)
        calc.dispersion_xc = R2SCAN_DISPERSION_XC
        calc._d3_model = None
        calc._install_inner(_FakeInnerMACE())
        calc.implemented_properties = ["energy", "forces"]
        calc._dispersion_energy_forces = lambda _atoms: (d3_e, d3_f)  # type: ignore[assignment,method-assign]
        return calc

    # Order 1: get_forces() first (e.g. ASE NEB), then get_potential_energy() at same geometry.
    a1 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a1.calc = _make_stub_mace()
    np.testing.assert_allclose(a1.get_forces(), 1.0 + d3_f)
    assert a1.get_potential_energy() == pytest.approx(-10.0 + d3_e)
    assert a1.calc.results["free_energy"] == pytest.approx(-10.0 + d3_e)

    # Order 2: get_potential_energy() first, then get_forces() at same geometry.
    a2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a2.calc = _make_stub_mace()
    assert a2.get_potential_energy() == pytest.approx(-10.0 + d3_e)
    np.testing.assert_allclose(a2.get_forces(), 1.0 + d3_f)

    # Energy-only inner calculator: do not fabricate a missing forces key.
    class _EnergyOnlyInner(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -10.0}

    calc_e = _make_stub_mace()
    calc_e._install_inner(_EnergyOnlyInner())
    calc_e.calculate(a2, properties=["energy"])
    assert calc_e.results["energy"] == pytest.approx(-10.0 + d3_e)
    assert "forces" not in calc_e.results


def test_torchsim_mace_model_name_none_falls_back_to_matpes_r2scan() -> None:
    """F10: explicit model_name=None or '' falls back to MATPES_R2SCAN_MODEL."""
    from scgo.calculators.dispersion import (
        MATPES_R2SCAN_MODEL,
        R2SCAN_DISPERSION_XC,
        dispersion_xc_for_mace_kwargs,
    )
    from scgo.calculators.torchsim_params import build_torchsim_params

    for bad_name in (None, "", "   "):
        kw = build_torchsim_params("MACE", {"model_name": bad_name})
        assert kw["mace_model_name"] == MATPES_R2SCAN_MODEL
        assert kw["dispersion_xc"] == R2SCAN_DISPERSION_XC
        assert dispersion_xc_for_mace_kwargs({"model_name": bad_name}) == (
            R2SCAN_DISPERSION_XC
        )


@pytest.mark.parametrize("bad_delta", [0.0, -1e-3, float("nan"), float("inf")])
def test_r2scan_d3_hessian_rejects_invalid_delta(bad_delta: float) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from ase import Atoms

    from scgo.calculators.dispersion import r2scan_d3_hessian

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(SCGOValidationError, match="finite positive delta"):
        r2scan_d3_hessian(atoms, object(), delta=bad_delta)


def test_r2scan_d3_hessian_tail_chunk_oom_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tail chunk OOM halves ``b_len`` (not ``step_chunk``) and raises once ``b_len <= 1``."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")

    import numpy as np
    from ase import Atoms

    from scgo.calculators import dispersion as disp

    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])  # 6 total displacements
    seen_chunks: list[int] = []

    class _OomModel:
        device, dtype = torch.device("cpu"), torch.float64

        def __init__(self, fail_pred: Any) -> None:
            self._fail_pred = fail_pred

        def __call__(self, state: Any) -> dict[str, Any]:
            n_sys = int(state.n_systems)
            seen_chunks.append(n_sys)
            if self._fail_pred(len(seen_chunks), n_sys):
                raise RuntimeError("CUDA out of memory")
            return {"forces": -2.0 * state.positions}

    monkeypatch.setattr(disp, "release_gpu_memory", lambda **_kw: "")
    hess = disp.r2scan_d3_hessian(
        atoms, _OomModel(lambda idx, n: idx == 2 and n == 2), delta=1e-2, chunk_size=4
    )
    assert seen_chunks == [4, 2, 1, 1]
    np.testing.assert_allclose(hess, 2.0 * np.eye(3), atol=1e-10)

    seen_chunks.clear()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        disp.r2scan_d3_hessian(
            atoms, _OomModel(lambda _i, n: n == 1), delta=1e-2, chunk_size=5
        )
    assert seen_chunks.count(1) == 1


def test_r2scan_d3_hessian_releases_cuda_vram_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-OOM failure on CUDA still runs ``release_gpu_memory`` in ``finally``."""
    import torch
    import torch_sim as ts
    from ase import Atoms

    from scgo.calculators import dispersion as disp

    released = patch_release_gpu_memory(monkeypatch, disp, return_value="")

    class _CudaErrorModel:
        device = "cuda:0"
        dtype = torch.float64

        def __call__(self, _state: object) -> dict[str, object]:
            raise RuntimeError("kernel failure")

    # Initialize state on CPU even though model reports cuda:0.
    real_init = ts.initialize_state
    monkeypatch.setattr(
        ts,
        "initialize_state",
        lambda atoms, _dev, dt: real_init(atoms, torch.device("cpu"), dt),
    )
    with pytest.raises(RuntimeError, match="kernel failure"):
        disp.r2scan_d3_hessian(
            Atoms("H", positions=[[0.0, 0.0, 0.0]]), _CudaErrorModel()
        )
    assert released == [{"device": "cuda:0"}]


def test_wrap_model_with_r2scan_d3_does_not_double_wrap_and_checks_nested_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``wrap_model_with_r2scan_d3`` is idempotent across nested ``SumModel``s and rejects non-r2SCAN D3."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from torch_sim.models.dispersion import D3DispersionModel
    from torch_sim.models.interface import SumModel

    from scgo.calculators import dispersion as disp

    def _make_stub_d3(*, a1: float = disp.R2SCAN_D3BJ_A1) -> Any:
        return make_dummy_torchsim_model(
            cls_name="_StubD3",
            base_cls=D3DispersionModel,
            extra_attrs={
                "a1": a1,
                "a2": disp.R2SCAN_D3BJ_A2,
                "s8": disp.R2SCAN_D3BJ_S8,
                "s6": disp.R2SCAN_D3BJ_S6,
            },
        )

    make_calls = 0

    def _fake_make_d3(**_kw: Any) -> Any:
        nonlocal make_calls
        make_calls += 1
        return _make_stub_d3()

    monkeypatch.setattr(disp, "make_r2scan_d3_model", _fake_make_d3)
    base = make_dummy_torchsim_model(cls_name="_BaseModel")
    wrapped = disp.wrap_model_with_r2scan_d3(base)
    assert (
        isinstance(wrapped, SumModel) and len(wrapped.models) == 2 and make_calls == 1
    )
    assert disp.wrap_model_with_r2scan_d3(wrapped) is wrapped
    assert len(wrapped.models) == 2 and make_calls == 1

    # Nested SumModel containing r2SCAN-D3 must not double-wrap.
    extra = make_dummy_torchsim_model(cls_name="_ExtraModel")
    nested_r2scan = SumModel(wrapped, extra)
    assert disp.wrap_model_with_r2scan_d3(nested_r2scan) is nested_r2scan
    assert make_calls == 1

    # Nested SumModel containing non-r2SCAN D3 must raise SCGOValidationError.
    nested_other_d3 = SumModel(SumModel(base, _make_stub_d3(a1=0.123)), extra)
    with pytest.raises(SCGOValidationError, match="non-r²SCAN or multiple"):
        disp.wrap_model_with_r2scan_d3(nested_other_d3)

    # Missing D3 coefficients must return False (not vacuous True).
    fake_d3 = type(
        "D3DispersionModel", (), {"a1": None, "a2": None, "s8": None, "s6": None}
    )()
    assert not disp.is_r2scan_d3_model(fake_d3)


def test_add_r2scan_d3_hessian_adds_d3_term_and_reuses_f64_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """add_r2scan_d3_hessian adds H_D3 to H_base and reuses _d3_model when reuse_f64_model=True."""
    import numpy as np
    from ase import Atoms

    from scgo.calculators import dispersion as disp

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    h_base = np.eye(6, dtype=np.float64) * 2.0
    h_d3 = np.eye(6, dtype=np.float64) * 0.5
    shared_d3 = object()

    class _Holder:
        dispersion_xc: str | None = disp.R2SCAN_DISPERSION_XC
        device = "cpu"
        _d3_model = shared_d3
        _d3_hessian_model = None

    monkeypatch.setattr(disp, "r2scan_d3_hessian", lambda _a, _m: h_d3)
    holder = _Holder()
    total = disp.add_r2scan_d3_hessian(holder, atoms, h_base, reuse_f64_model=True)
    np.testing.assert_allclose(total, h_base + h_d3)
    assert holder._d3_hessian_model is shared_d3

    # Disabled dispersion returns H_base unchanged.
    holder.dispersion_xc = None
    np.testing.assert_allclose(
        disp.add_r2scan_d3_hessian(holder, atoms, h_base), h_base
    )


def test_calculator_normalization_helpers_and_oom_bisection_ladder(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Cover canonical_model_kind, prepare_hessian_atoms, step_down_scaler, run_items_recovering_oom, MACE reload warning."""
    from ase import Atoms
    from ase.constraints import FixAtoms

    from scgo.calculators import torchsim_autobatch as ab
    from scgo.calculators import torchsim_helpers as tsh
    from scgo.calculators.inner_calculator import prepare_hessian_atoms
    from scgo.calculators.torchsim_params import canonical_model_kind

    assert canonical_model_kind("UMA") == "fairchem"
    assert canonical_model_kind("MACE") == "mace"
    assert canonical_model_kind("UPET") == "upet"

    from types import SimpleNamespace

    at = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    at.set_constraint(FixAtoms(indices=[0]))
    clean = prepare_hessian_atoms(SimpleNamespace(atoms=None), at)  # type: ignore[arg-type]
    assert clean is not None and clean.constraints == [] and clean.calc is None

    assert ab.step_down_scaler(100.0, 10.0, 0.5) == pytest.approx(50.0)
    assert ab.step_down_scaler(15.0, 10.0, 0.5) == pytest.approx(
        10.0 * ab.OOM_SCALER_FLOOR_CLAMP_RATIO
    )
    assert ab.step_down_scaler(10.0, 10.0, 0.5) is None

    # Real OOM bisection in run_items_recovering_oom splits batches of >1 items.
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

    # MACE calculator with failed live-module extraction logs a reload warning.
    class _StubMace:
        model_name = "mace_matpes_0"
        dispersion_xc = None

    from scgo.utils import torchsim_policy as tsp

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

    # #110: resolve_relax_max_steps, register_torchsim_warning_filters, call_torchsim_quiet.
    import logging

    from scgo.calculators.ase_batch_relaxer import resolve_relax_max_steps
    from scgo.exceptions import SCGOValidationError

    assert resolve_relax_max_steps(5, 10) == 5
    assert resolve_relax_max_steps(None, 10) == 10
    with pytest.raises(SCGOValidationError, match="requires steps"):
        resolve_relax_max_steps(None, None)
    with pytest.raises(SCGOValidationError, match="max_steps >= 0"):
        resolve_relax_max_steps(-1, 10)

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
