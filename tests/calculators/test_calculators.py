"""Tests for calculator helper functions."""

import pytest


class TestMaceHelpers:
    """Tests for MACE calculator helpers."""

    def test_mace_calculator_import(self):
        from scgo.calculators.mace_helpers import MACE

        assert MACE is not None and callable(MACE)

    def test_mace_urls_enum(self):
        from scgo.calculators.mace_helpers import MaceUrls

        expected = {
            "mace_mp_small",
            "mace_mpa_medium",
            "mace_off_small",
            "mace_matpes_0",
        }
        assert expected.issubset(MaceUrls.__members__.keys())
        for name in expected:
            assert MaceUrls[name].startswith("https://")

    @pytest.mark.requires_mace
    @pytest.mark.slow
    def test_mace_calculator_initialization(self):
        from scgo.calculators.mace_helpers import MACE
        from scgo.exceptions import SCGOConfigurationError

        try:
            calc = MACE(model_name="mace_mp_small")
        except (FileNotFoundError, OSError, RuntimeError, SCGOConfigurationError) as e:
            pytest.skip(f"MACE init failed (e.g. missing model or mixed MLIP env): {e}")
        assert calc is not None
        assert calc.model_name == "mace_mp_small"
        assert calc.default_dtype == "float64"
        assert calc.dispersion_xc is None
        assert isinstance(calc.device, str) and calc.device
        assert calc._inner is not None
        assert calc.implemented_properties == ["energy", "forces"]
        assert not hasattr(calc, "_mace_calc")


class TestAseBatchRelaxerSurfaceMode:
    """K1: the plain-ASE batch relaxer must not gas-phase-center slabs."""

    @staticmethod
    def _slab_with_adsorbate():
        from ase.build import add_adsorbate, fcc111
        from ase.constraints import FixAtoms

        slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
        slab.pbc = True
        n_slab = len(slab)
        add_adsorbate(slab, "Cu", height=2.0, position=(1.0, 1.0))
        slab.set_constraint(FixAtoms(indices=list(range(n_slab))))
        slab.set_tags([0] * n_slab + [1])
        return slab, n_slab

    def test_surface_mode_keeps_slab_positions(self):
        import numpy as np
        from ase.calculators.emt import EMT

        from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

        atoms, n_slab = self._slab_with_adsorbate()
        original = atoms.get_positions()[:n_slab].copy()

        relaxer = AseBatchRelaxer(
            EMT(), force_tol=0.05, max_steps=0, surface_mode=True, n_slab=n_slab
        )
        _energy, relaxed = relaxer.relax_batch([atoms], steps=0)[0]

        assert np.allclose(relaxed.get_positions()[:n_slab], original)

    def test_default_mode_recenters_the_whole_system(self):
        import numpy as np
        from ase.calculators.emt import EMT

        from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

        atoms, n_slab = self._slab_with_adsorbate()
        original = atoms.get_positions()[:n_slab].copy()

        relaxer = AseBatchRelaxer(EMT(), force_tol=0.05, max_steps=0)
        _energy, relaxed = relaxer.relax_batch([atoms], steps=0)[0]

        # Gas-phase canonicalization translates every atom, slab included.
        assert not np.allclose(relaxed.get_positions()[:n_slab], original)

    def test_ga_passes_surface_mode_to_the_ase_relaxer(
        self, monkeypatch, surface_config_pt111, tmp_path
    ):
        """The GA construction site must forward surface_mode / n_slab by behaviour."""
        from ase.calculators.emt import EMT
        from numpy.random import default_rng

        from scgo.algorithms import ga_go

        captured: dict = {}
        sentinel = type("RelaxerProbe", (Exception,), {})

        class _SpyRelaxer:
            def __init__(self, calculator, **kwargs):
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


def test_mace_calculator_stores_resolved_device(monkeypatch):
    """K6: an explicit ``device="cpu"`` must be readable from the calculator."""
    from unittest.mock import MagicMock

    from scgo.calculators import mace_helpers

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )
    monkeypatch.setattr(
        mace_helpers, "mace_mp", lambda **_kwargs: MagicMock(name="mace_calc")
    )

    calc = mace_helpers.MACE(model_name="mace_matpes_0", device="cpu")
    assert calc.device == "cpu"
    assert calc.model_name == "mace_matpes_0"
    assert calc.default_dtype == "float64"
    assert calc.dispersion_xc == "r2scan"
    assert calc._inner is not None
    assert calc.implemented_properties == ["energy", "forces"]
    assert not hasattr(calc, "_mace_calc")


def test_mace_calculate_augments_only_present_inner_results(monkeypatch):
    """D3 augments every energy/force entry populated in ``results`` without fabricating missing keys."""
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from scgo.calculators import mace_helpers

    class _InnerBoth(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties or ["energy"], system_changes or [])
            self.results = {
                "energy": -1.0,
                "forces": np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
            }

    class _InnerEnergyOnly(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties or ["energy"], system_changes or [])
            self.results = {"energy": -1.0}

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )
    monkeypatch.setattr(mace_helpers, "mace_mp", lambda **_kwargs: _InnerBoth())

    calc = mace_helpers.MACE(model_name="mace_matpes_0", device="cpu")
    monkeypatch.setattr(
        calc,
        "_dispersion_energy_forces",
        lambda _atoms: (-0.25, np.array([[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]])),
    )

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    calc.calculate(atoms, properties=["energy"])
    assert calc.results["energy"] == pytest.approx(-1.25)
    # Cached inner forces must also carry D3 so a follow-up get_forces() is consistent.
    assert np.allclose(calc.results["forces"], [[6.0, 0.0, 0.0], [-6.0, 0.0, 0.0]])

    monkeypatch.setattr(mace_helpers, "mace_mp", lambda **_kwargs: _InnerEnergyOnly())
    calc_e = mace_helpers.MACE(model_name="mace_matpes_0", device="cpu")
    monkeypatch.setattr(
        calc_e,
        "_dispersion_energy_forces",
        lambda _atoms: (-0.25, np.array([[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]])),
    )
    calc_e.calculate(atoms, properties=["energy"])
    assert calc_e.results["energy"] == pytest.approx(-1.25)
    assert "forces" not in calc_e.results


def test_inner_delegating_calculator_guards_none_copies_results_and_resets():
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from scgo.calculators.inner_calculator import InnerDelegatingCalculator
    from scgo.exceptions import SCGORuntimeError

    calc = InnerDelegatingCalculator()
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(SCGORuntimeError, match="no inner calculator"):
        calc.calculate(atoms, properties=["energy"])

    reset_calls: list[str] = []

    class _DummyInner(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties or ["energy"], system_changes or [])
            self.results = {"energy": -2.5}

        def reset(self):
            reset_calls.append("reset")
            super().reset()

    inner = _DummyInner()
    calc._install_inner(inner)
    calc.calculate(atoms, properties=["energy"])
    assert calc.results == {"energy": -2.5}
    assert calc.results is not inner.results

    calc.reset()
    assert reset_calls == ["reset"]
    assert calc.results == {}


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
def test_resolve_torch_device_valid(device, allow_mps, expected):
    from scgo.calculators.torch_device import resolve_torch_device

    assert (
        resolve_torch_device(device, allow_mps=allow_mps, backend_name="Test")
        == expected
    )


@pytest.mark.parametrize(
    ("device", "allow_mps"),
    [
        ("mps:0", False),
        ("mps:1", True),
        ("mps:bogus", True),
        ("cuda:", False),
        ("cuda:bogus", False),
        ("cuda:-1", False),
        ("tpu", True),
    ],
)
def test_resolve_torch_device_invalid_raises(device, allow_mps):
    from scgo.calculators.torch_device import resolve_torch_device
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="unsupported device"):
        resolve_torch_device(device, allow_mps=allow_mps, backend_name="Test")


def test_build_torchsim_params_fairchem_missing_model_name_raises_validation_error():
    from scgo.calculators.torchsim_params import build_torchsim_params
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="model_name"):
        build_torchsim_params("UMA", {})
    with pytest.raises(SCGOValidationError, match="model_name"):
        build_torchsim_params("fairchem", {"task_name": "oc25"})


def test_mace_get_hessian_and_finalize_cuda_cleanup(monkeypatch):
    import numpy as np
    import torch
    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from scgo.calculators import inner_calculator as ic
    from scgo.calculators import mace_helpers as mh
    from scgo.exceptions import SCGOConfigurationError

    gpu_releases: list[int] = []
    monkeypatch.setattr(ic, "release_gpu_memory", lambda: gpu_releases.append(1) or "")
    h_cuda = ic.finalize_analytical_hessian(
        np.ones((3, 3), dtype=np.float64), 1, device="cuda:0"
    )
    assert h_cuda.shape == (3, 3)
    assert gpu_releases == [1]

    lin = torch.nn.Linear(2, 2)
    lin.weight.grad = torch.ones_like(lin.weight)

    class _InnerWithHessian(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.model = lin
            self.results = {"hessian": "cached"}

        def get_hessian(self, atoms=None):
            n = 3 * len(atoms)
            return np.eye(n, dtype=np.float64)

    monkeypatch.setattr(mh, "ensure_mace_uma_not_both_installed", lambda: None)
    monkeypatch.setattr(mh, "mace_mp", lambda **_kw: Calculator())
    calc_no_h = mh.MACE(model_name="mace_mp_small", device="cpu")
    assert calc_no_h.get_hessian(Atoms()).shape == (0, 0)
    with pytest.raises(SCGOConfigurationError, match="does not implement get_hessian"):
        calc_no_h.get_hessian(Atoms("H", positions=[[0.0, 0.0, 0.0]]))

    monkeypatch.setattr(mh, "mace_mp", lambda **_kw: _InnerWithHessian())
    monkeypatch.setattr(mh, "make_r2scan_d3_model", lambda **_kw: "fake_d3")
    monkeypatch.setattr(
        mh,
        "r2scan_d3_hessian",
        lambda atoms, mod: (
            2.0 * np.eye(3 * len(atoms)) if mod == "fake_d3" else np.zeros((3, 3))
        ),
    )
    calc_d3 = mh.MACE(model_name="mace_matpes_0", device="cpu")
    h_tot = calc_d3.get_hessian(Atoms("H", positions=[[0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(h_tot, 3.0 * np.eye(3))
    assert lin.weight.grad is None
    assert calc_d3._inner.results == {}
