"""Tests for calculator helper functions."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms

from tests.calculators.conftest import patch_mps_available, patch_release_gpu_memory


class TestMaceHelpers:
    """Tests for MACE calculator helpers."""

    def test_torch_load_weights_only_false_restores_original(self) -> None:
        torch = pytest.importorskip("torch")
        from scgo.calculators.mace_helpers import torch_load_weights_only_false

        original = torch.load
        seen: list[bool | None] = []

        def _probe(*args: Any, **kwargs: Any) -> dict[str, bool]:
            _ = args
            seen.append(kwargs.get("weights_only"))
            return {"ok": True}

        torch.load = _probe
        try:
            with torch_load_weights_only_false():
                assert torch.load is not _probe
                torch.load("ignored")
                torch.load("explicit", weights_only=True)
                assert seen == [False, True]
            assert torch.load is _probe
        finally:
            torch.load = original
        assert torch.load is original

    def test_torch_load_weights_only_false_is_thread_scoped_and_concurrent_safe(
        self,
    ) -> None:
        """Only threads inside the context get weights_only=False; patch never leaks."""
        torch = pytest.importorskip("torch")
        from scgo.calculators.mace_helpers import torch_load_weights_only_false

        original = torch.load
        results: dict[str, bool | None] = {}
        in_ctx = threading.Event()
        outside_done = threading.Event()
        both_entered = threading.Barrier(2)

        def _probe(tag: str, **kwargs: Any) -> dict[str, bool]:
            results[tag] = kwargs.get("weights_only")
            return {"ok": True}

        torch.load = _probe
        try:

            def _worker_inside() -> None:
                with torch_load_weights_only_false():
                    in_ctx.set()
                    outside_done.wait(timeout=5.0)
                    torch.load("inside_a")

            def _worker_outside() -> None:
                in_ctx.wait(timeout=5.0)
                torch.load("outside_b")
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

            def _concurrent_nested(tag: str) -> None:
                with torch_load_weights_only_false():
                    both_entered.wait(timeout=5.0)
                    with torch_load_weights_only_false():
                        torch.load(f"{tag}_inner")
                    torch.load(f"{tag}_outer")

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
            torch.load = original
        assert torch.load is original

    @pytest.mark.requires_mace
    @pytest.mark.slow
    def test_mace_calculator_initialization(self) -> None:
        import os
        import urllib.error

        from scgo.calculators.mace_helpers import MACE

        try:
            calc = MACE(model_name="mace_mp_small")
        except urllib.error.HTTPError:
            raise
        except (
            ConnectionError,
            TimeoutError,
            urllib.error.URLError,
        ) as e:
            if os.environ.get("CI"):
                raise
            pytest.skip(f"MACE weights unavailable offline: {e}")
        assert calc.model_name == "mace_mp_small"
        assert calc.default_dtype == "float64"
        assert calc.dispersion_xc is None
        assert isinstance(calc.device, str) and calc.device
        assert calc._inner is not None
        assert calc.implemented_properties == ["energy", "forces"]


class TestAseBatchRelaxerSurfaceMode:
    """The plain-ASE batch relaxer must not gas-phase-center slabs."""

    @staticmethod
    def _slab_with_adsorbate() -> tuple[Atoms, int]:
        from ase.build import add_adsorbate, fcc111
        from ase.constraints import FixAtoms

        slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
        slab.pbc = True
        n_slab = len(slab)
        add_adsorbate(slab, "Cu", height=2.0, position=(1.0, 1.0))
        slab.set_constraint(FixAtoms(indices=list(range(n_slab))))
        slab.set_tags([0] * n_slab + [1])
        return slab, n_slab

    def test_surface_mode_vs_default_mode_slab_positions(self) -> None:
        import numpy as np
        from ase.calculators.emt import EMT

        from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

        atoms, n_slab = self._slab_with_adsorbate()
        original = atoms.get_positions()[:n_slab].copy()

        surface_relaxer = AseBatchRelaxer(
            EMT(), force_tol=0.05, max_steps=0, surface_mode=True, n_slab=n_slab
        )
        _e_surf, relaxed_surf = surface_relaxer.relax_batch([atoms], steps=0)[0]
        assert np.allclose(relaxed_surf.get_positions()[:n_slab], original)

        gas_relaxer = AseBatchRelaxer(EMT(), force_tol=0.05, max_steps=0)
        _e_gas, relaxed_gas = gas_relaxer.relax_batch([atoms], steps=0)[0]
        # Gas-phase canonicalization translates every atom, slab included.
        assert not np.allclose(relaxed_gas.get_positions()[:n_slab], original)

    def test_ase_batch_relaxer_does_not_mutate_caller_key_value_pairs(self) -> None:
        from ase.calculators.emt import EMT

        from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

        atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        atoms.info["key_value_pairs"] = {"origin": "caller", "raw_score": 123.0}
        orig_kvp = dict(atoms.info["key_value_pairs"])

        relaxer = AseBatchRelaxer(EMT(), force_tol=0.05, max_steps=1)
        _energy, relaxed = relaxer.relax_batch([atoms], steps=1)[0]

        assert atoms.info["key_value_pairs"] == orig_kvp
        assert relaxed.info["key_value_pairs"] is not atoms.info["key_value_pairs"]

    def test_ga_passes_surface_mode_to_the_ase_relaxer(
        self,
        monkeypatch: pytest.MonkeyPatch,
        surface_config_pt111: Any,
        tmp_path: Path,
    ) -> None:
        """The GA construction site must forward surface_mode / n_slab by behaviour."""
        from ase.calculators.emt import EMT
        from numpy.random import default_rng

        from scgo.algorithms import ga_go

        captured: dict[str, Any] = {}
        sentinel = type("RelaxerProbe", (Exception,), {})

        class _SpyRelaxer:
            def __init__(self, calculator: Any, **kwargs: Any) -> None:
                _ = calculator
                captured.update(kwargs)
                raise sentinel()

        # Patch the name the GA module actually binds when building the relaxer.
        monkeypatch.setattr(
            "scgo.algorithms.geneticalgorithm_go_torchsim.AseBatchRelaxer",
            _SpyRelaxer,
        )

        with pytest.raises(sentinel):
            ga_go(
                ["Pt", "Pt"],
                output_dir=str(tmp_path / "relaxer_probe"),
                calculator=EMT(),
                rng=default_rng(42),
                system_type="surface_cluster",
                surface_config=surface_config_pt111,
                niter=1,
                population_size=2,
                niter_local_relaxation=5,
                batch_size=2,
                offspring_fraction=0.5,
                early_stopping_niter=0,
                n_jobs_population_init=1,
            )

        assert captured.get("surface_mode") is True
        assert captured.get("n_slab") == len(surface_config_pt111.slab)


def test_mace_calculator_stores_resolved_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``device="cpu"`` must be readable from the calculator."""
    from unittest.mock import MagicMock

    from scgo.calculators import mace_helpers

    captured_kw: dict[str, Any] = {}

    def _fake_mace_mp(**kwargs: Any) -> Any:
        captured_kw.update(kwargs)
        return MagicMock(name="mace_calc")

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )
    monkeypatch.setattr(mace_helpers, "mace_mp", _fake_mace_mp)

    calc = mace_helpers.MACE(model_name="mace_matpes_0", device="cpu")
    assert calc.device == "cpu"
    assert calc.model_name == "mace_matpes_0"
    assert calc.default_dtype == "float64"
    assert calc.dispersion_xc == "r2scan"
    assert calc._inner is not None
    assert captured_kw == {
        "model": mace_helpers.MaceUrls.mace_matpes_0.value,
        "device": "cpu",
        "default_dtype": "float64",
    }
    assert calc.implemented_properties == ["energy", "forces"]


def test_inner_delegating_calculator_guards_none_copies_results_and_resets() -> None:
    from ase.calculators.calculator import Calculator, all_changes

    from scgo.calculators.inner_calculator import InnerDelegatingCalculator
    from scgo.exceptions import SCGORuntimeError

    calc = InnerDelegatingCalculator()
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(SCGORuntimeError, match="no inner calculator"):
        calc.calculate(atoms, properties=["energy"])

    reset_calls: list[str] = []
    seen_changes: list[list[str]] = []

    class _DummyInner(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(
            self,
            atoms: Atoms | None = None,
            properties: list[str] | None = None,
            system_changes: list[str] | None = None,
        ) -> None:
            changes = list(all_changes) if system_changes is None else system_changes
            seen_changes.append(list(changes))
            super().calculate(atoms, properties or ["energy"], changes)
            self.results = {"energy": -2.5, "forces": [[0.0, 0.0, 0.0]]}

        def reset(self) -> None:
            reset_calls.append("reset")
            super().reset()

    inner = _DummyInner()
    calc._install_inner(inner)
    calc.calculate(atoms, properties=["energy"])
    assert calc.results["energy"] == pytest.approx(-2.5)
    assert calc.results is not inner.results

    calc.reset()
    assert reset_calls == ["reset"]
    assert calc.results == {}

    # After _inner.reset() (e.g. get_hessian), calculate passes all_changes.
    calc.calculate(atoms, properties=["energy"], system_changes=list(all_changes))
    inner.reset()
    assert inner.atoms is None
    calc.calculate(atoms, properties=["forces"], system_changes=["positions"])
    assert seen_changes[-1] == list(all_changes)


@pytest.mark.parametrize(
    ("device", "allow_mps", "expected"),
    [
        ("cpu", False, "cpu"),
        ("cuda", False, "cuda"),
        ("cuda:0", False, "cuda:0"),
        ("cuda:12", False, "cuda:12"),
        ("mps", True, "mps"),
        ("mps:0", True, "mps:0"),
    ],
)
def test_resolve_torch_device_valid(
    device: str,
    allow_mps: bool,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scgo.calculators.torch_device import resolve_torch_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 16)
    patch_mps_available(monkeypatch, available=True)

    assert (
        resolve_torch_device(device, allow_mps=allow_mps, backend_name="Test")
        == expected
    )


def test_resolve_torch_device_unavailable_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scgo.calculators.torch_device import resolve_torch_device
    from scgo.exceptions import SCGOConfigurationError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SCGOConfigurationError, match="CUDA is not available"):
        resolve_torch_device("cuda", allow_mps=False, backend_name="Test")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SCGOConfigurationError, match="only 1 CUDA device"):
        resolve_torch_device("cuda:2", allow_mps=False, backend_name="Test")


@pytest.mark.parametrize(
    ("device", "allow_mps"),
    [
        ("mps:0", False),
        ("mps:1", True),
        ("mps:bogus", True),
        ("cuda:", False),
        ("cuda:bogus", False),
        ("cuda:-1", False),
        ("cuda:\u00b2", False),
        ("cuda:\u0660", False),
        ("tpu", True),
    ],
)
def test_resolve_torch_device_invalid_raises(device: str, allow_mps: bool) -> None:
    from scgo.calculators.torch_device import resolve_torch_device
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="unsupported device"):
        resolve_torch_device(device, allow_mps=allow_mps, backend_name="Test")


def test_build_torchsim_params_fairchem_missing_model_name_raises_validation_error() -> (
    None
):
    from scgo.calculators.torchsim_params import build_torchsim_params
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="model_name"):
        build_torchsim_params("UMA", {})
    with pytest.raises(SCGOValidationError, match="model_name"):
        build_torchsim_params("fairchem", {"task_name": "oc25"})


def test_mace_get_hessian_and_finalize_cuda_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from ase.calculators.calculator import Calculator

    torch = pytest.importorskip("torch")
    from scgo.calculators import dispersion as disp
    from scgo.calculators import inner_calculator as ic
    from scgo.calculators import mace_helpers as mh

    gpu_releases = patch_release_gpu_memory(monkeypatch, ic, return_value="")
    h_cuda = ic.evaluate_analytical_hessian(
        lambda: np.ones((3, 3), dtype=np.float64), 1, device="cuda:0"
    )
    assert h_cuda.shape == (3, 3)
    assert gpu_releases == [{"device": "cuda:0"}]

    lin = torch.nn.Linear(2, 2)
    lin.weight.grad = torch.ones_like(lin.weight)

    class _InnerWithHessian(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.model = lin
            self.results = {"hessian": "cached"}

        def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
            assert atoms is not None
            n = 3 * len(atoms)
            return np.eye(n, dtype=np.float64)

    monkeypatch.setattr(mh, "ensure_mace_uma_not_both_installed", lambda: None)
    monkeypatch.setattr(mh, "mace_mp", lambda **_kw: Calculator())
    calc_no_h = mh.MACE(model_name="mace_mp_small", device="cpu")
    assert calc_no_h.get_hessian(Atoms()).shape == (0, 0)
    with pytest.raises(NotImplementedError, match="does not implement get_hessian"):
        calc_no_h.get_hessian(Atoms("H", positions=[[0.0, 0.0, 0.0]]))

    monkeypatch.setattr(mh, "mace_mp", lambda **_kw: _InnerWithHessian())
    monkeypatch.setattr(disp, "make_r2scan_d3_model", lambda **_kw: "fake_d3")
    monkeypatch.setattr(
        disp,
        "r2scan_d3_hessian",
        lambda atoms, mod: (
            2.0 * np.eye(3 * len(atoms)) if mod == "fake_d3" else np.zeros((3, 3))
        ),
    )
    calc_d3 = mh.MACE(model_name="mace_matpes_0", device="cpu")
    h_tot = calc_d3.get_hessian(Atoms("H", positions=[[0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(h_tot, 3.0 * np.eye(3))
    assert lin.weight.grad is None
    assert calc_d3._inner is not None
    assert calc_d3._inner.results == {}


def test_ase_batch_relaxer_non_finite_and_stale_tag_clearing(
    monkeypatch: pytest.MonkeyPatch, pt2_atoms: Atoms
) -> None:
    import math

    from ase.calculators.emt import EMT

    from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
    from scgo.metadata.atoms import get_tag, set_tags

    monkeypatch.setattr(
        "scgo.calculators.ase_batch_relaxer.perform_local_relaxation",
        lambda *_a, **_kw: float("nan"),
    )
    nan_relaxer = AseBatchRelaxer(calculator=EMT(), force_tol=0.05, max_steps=2)
    res_nan = nan_relaxer.relax_batch([pt2_atoms.copy()], steps=2)
    assert len(res_nan) == 1
    _e_nan, out_nan = res_nan[0]
    assert get_tag(out_nan, "non_finite_energy") is True
    assert get_tag(out_nan, "relax_converged") is False

    monkeypatch.undo()
    stale = pt2_atoms.copy()
    set_tags(stale, non_finite_energy=True)
    ok_relaxer = AseBatchRelaxer(calculator=EMT(), force_tol=0.5, max_steps=1)
    res_ok = ok_relaxer.relax_batch([stale], steps=1)
    assert len(res_ok) == 1
    e_ok, out_ok = res_ok[0]
    assert math.isfinite(e_ok)
    assert get_tag(out_ok, "non_finite_energy") is None


def test_finalize_analytical_hessian_grad_tensor_and_cleanup() -> None:
    import numpy as np

    torch = pytest.importorskip("torch")
    from scgo.calculators.inner_calculator import (
        evaluate_analytical_hessian,
        finalize_analytical_hessian,
    )

    reset_calls: list[bool] = []

    class _DummyCalc:
        results: dict[str, Any] = {"energy": -1.0}

        def reset(self) -> None:
            reset_calls.append(True)
            self.results.clear()

    mod = torch.nn.Linear(2, 2)
    for param in mod.parameters():
        param.grad = torch.ones_like(param)

    raw = torch.tensor(
        [[1.0, 2.0, 0.0], [4.0, 5.0, 0.0], [0.0, 0.0, 3.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    calc = _DummyCalc()
    hess = evaluate_analytical_hessian(
        lambda: raw,
        n_atoms=1,
        calculator_to_reset=calc,
        modules_to_zero_grad=[mod],
    )
    assert hess.dtype == np.float64
    assert hess.shape == (3, 3)
    assert np.allclose(hess, hess.T)
    assert hess[0, 1] == pytest.approx(3.0)
    assert reset_calls == [True]
    assert all(p.grad is None for p in mod.parameters())
    assert calc.results == {}
    np.testing.assert_allclose(finalize_analytical_hessian(raw, 1), hess)

    # List of grad-tracking committee tensors also detaches and averages cleanly.
    t0 = torch.tensor(np.arange(36, dtype=np.float64).reshape(6, 6), requires_grad=True)
    t1 = (2.0 * t0 + 1.0).requires_grad_(True)
    out_list = finalize_analytical_hessian([t0, t1], n_atoms=2)
    avg = 0.5 * (t0.detach().numpy() + t1.detach().numpy())
    expected_avg = 0.5 * (avg + avg.T)
    assert out_list.shape == (6, 6)
    np.testing.assert_allclose(out_list, expected_avg)

    # Stacked MACE committee array shapes average and symmetrize without aliasing.
    h0 = np.arange(36, dtype=np.float64).reshape(6, 6)
    h1 = 2.0 * h0 + 1.0
    for shape in ((2, 6, 2, 3), (2, 2, 3, 2, 3), (2, 6, 6)):
        stacked = np.stack([h0, h1], axis=0).reshape(shape)
        out = finalize_analytical_hessian(stacked, n_atoms=2)
        assert out.shape == (6, 6)
        np.testing.assert_allclose(out, expected_avg)
        assert not np.shares_memory(out, stacked)


def test_devices_equivalent_resolves_bare_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bare ``'cuda'`` matches ``cuda:<current_device>``; canonical keys match equivalence."""
    torch = pytest.importorskip("torch")
    from scgo.calculators.torch_device import (
        as_torch_device,
        canonical_cuda_device_key,
        devices_equivalent,
    )
    from scgo.exceptions import SCGOValidationError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert as_torch_device("cpu") == torch.device("cpu")
    for flag in (True, False):
        with pytest.raises(SCGOValidationError, match="not bool"):
            as_torch_device(flag)
    assert devices_equivalent("cuda", "cuda:1") and devices_equivalent(
        "cuda:1", torch.device("cuda")
    )
    assert not devices_equivalent("cuda", "cuda:0") and not devices_equivalent(
        "cpu", "cuda"
    )
    assert devices_equivalent("mps", "mps:0")
    assert canonical_cuda_device_key("cuda") == "cuda:1"
    assert canonical_cuda_device_key("cpu:0") == "cpu"
    assert canonical_cuda_device_key("cpu") == "cpu"
    assert canonical_cuda_device_key("mps:0") == "mps"
    assert canonical_cuda_device_key("mps") == "mps"

    # Normalized strings and None/negative int validation in as_torch_device.
    assert as_torch_device(" CPU ") == torch.device("cpu")
    assert as_torch_device(" CUDA:1 ") == torch.device("cuda:1")
    with pytest.raises(SCGOValidationError, match="None"):
        as_torch_device(None)
    with pytest.raises(SCGOValidationError, match=">= 0"):
        as_torch_device(-1)

    # When CUDA is unavailable, canonical_cuda_device_key still matches devices_equivalent.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert devices_equivalent("cuda", "cuda:0")
    assert canonical_cuda_device_key("cuda") == "cuda:0"
    assert canonical_cuda_device_key("cuda:0") == "cuda:0"


def test_mark_non_finite_energy_tags_clears_info_and_kvp() -> None:
    """``mark_non_finite_energy_tags`` removes stale energy keys from both info and kvp."""
    from scgo.metadata.atoms import get_tag
    from scgo.utils.helpers import mark_non_finite_energy_tags

    atoms = Atoms("H", positions=[[0, 0, 0]])
    atoms.info.update(
        {
            "potential_energy": -1.0,
            "raw_score": 1.0,
            "key_value_pairs": {"potential_energy": -1.0, "raw_score": 1.0},
        }
    )
    mark_non_finite_energy_tags(atoms)
    assert "potential_energy" not in atoms.info and "raw_score" not in atoms.info
    assert (
        get_tag(atoms, "potential_energy") is None
        and get_tag(atoms, "raw_score") is None
    )
    assert get_tag(atoms, "non_finite_energy") is True


def test_ase_batch_relaxer_preserves_caller_point_group_constraint(
    pt2_atoms: Atoms,
) -> None:
    from ase.calculators.emt import EMT

    from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
    from scgo.symmetry.constraints import PointGroupProjection

    atoms = pt2_atoms.copy()
    atoms.set_constraint(
        PointGroupProjection(atoms, point_group="D2h", n_slab=0, tol=0.2)
    )
    relaxer = AseBatchRelaxer(calculator=EMT(), force_tol=0.5, max_steps=1)
    results = relaxer.relax_batch([atoms], steps=1)
    assert len(results) == 1
    _e, out = results[0]
    assert any(isinstance(c, PointGroupProjection) for c in out.constraints)

    # target_point_group="C1" (normalizes to None) must not strip caller's PG constraint.
    relaxer_c1 = AseBatchRelaxer(
        calculator=EMT(), force_tol=0.5, max_steps=1, target_point_group="C1"
    )
    _e2, out2 = relaxer_c1.relax_batch([atoms], steps=1)[0]
    assert any(isinstance(c, PointGroupProjection) for c in out2.constraints)


def test_ase_batch_relaxer_empty_batch_and_adsorbate_definition() -> None:
    from types import SimpleNamespace

    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from scgo.calculators.ase_batch_relaxer import (
        AseBatchRelaxer,
        resolve_relax_max_steps,
    )
    from scgo.calculators.inner_calculator import prepare_hessian_atoms
    from scgo.calculators.torchsim_params import canonical_model_kind
    from scgo.exceptions import SCGOValidationError
    from scgo.system_types.composition import AdsorbateDefinition

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
    )
    relaxer = AseBatchRelaxer(
        calculator=EMT(),
        max_steps=None,
        adsorbate_definition=ads_def,
    )
    assert relaxer.adsorbate_definition is ads_def
    assert relaxer.adsorbate_definition.n_core == 2
    # Empty batch returns [] before resolving max_steps=None.
    assert relaxer.relax_batch([]) == []

    with pytest.raises(SCGOValidationError, match="AdsorbateDefinition"):
        AseBatchRelaxer(
            calculator=EMT(),
            adsorbate_definition={"core_symbols": ["Pt", "Pt"]},  # type: ignore[arg-type]
        )

    assert canonical_model_kind("UMA") == "fairchem"
    assert canonical_model_kind("MACE") == "mace"
    assert canonical_model_kind("UPET") == "upet"

    at = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    at.set_constraint(FixAtoms(indices=[0]))
    clean = prepare_hessian_atoms(SimpleNamespace(atoms=None), at)  # type: ignore[arg-type]
    assert clean is not None and clean.constraints == [] and clean.calc is None

    assert resolve_relax_max_steps(5, 10) == 5
    assert resolve_relax_max_steps(None, 10) == 10
    with pytest.raises(SCGOValidationError, match="requires steps"):
        resolve_relax_max_steps(None, None)
    with pytest.raises(SCGOValidationError, match="max_steps >= 0"):
        resolve_relax_max_steps(-1, 10)


def test_normalize_pbc_tensor_validates_shapes_and_torch_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scgo.calculators import torch_device as td
    from scgo.exceptions import SCGOConfigurationError, SCGOValidationError

    pbc_0d = td.normalize_pbc_tensor(torch.tensor(True), n_systems=4, device="cpu")
    assert tuple(pbc_0d.shape) == (4, 3) and bool(pbc_0d.all())

    pbc_1x3 = td.normalize_pbc_tensor(
        torch.tensor([[True, True, False]]), n_systems=3, device="cpu"
    )
    assert torch.equal(pbc_1x3, torch.tensor([[True, True, False]] * 3))

    for bad_pbc in (
        [True, False],
        [[True, False]],
        [[True, True, False]] * 3,
        [[[True]]],
    ):
        with pytest.raises(SCGOValidationError, match="pbc tensor"):
            td.normalize_pbc_tensor(bad_pbc, n_systems=2, device="cpu")

    monkeypatch.setattr(td, "torch", None)
    with pytest.raises(SCGOConfigurationError, match="PyTorch is not installed"):
        td.normalize_pbc_tensor(True, n_systems=1, device="cpu")
