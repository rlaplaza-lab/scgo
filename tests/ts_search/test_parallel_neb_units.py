"""Fast CPU unit tests for native TorchSim ``relax_neb_bands``, ``NebRunConfig``, and parallel NEB helpers."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

if TYPE_CHECKING:
    import torch

torch = pytest.importorskip("torch")
pytest.importorskip("torch_sim")
from torch_sim.models.interface import ModelInterface  # noqa: E402

from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer  # noqa: E402
from scgo.calculators.torchsim_neb import NebBandRelaxOutput  # noqa: E402
from scgo.exceptions import SCGORuntimeError, SCGOValidationError  # noqa: E402
from scgo.initialization.initialization_config import (  # noqa: E402
    CLASH_HARD_CAP_FACTOR,
)
from scgo.ts_search.neb_checkpoint import (  # noqa: E402
    attach_singlepoint_from_relax_output,
)
from scgo.ts_search.neb_interpolation import (  # noqa: E402
    _forces_from_relaxer,
    _image_has_cached_forces,
    evaluate_bands_single_point,
    neb_stage2_step_budget,
)
from scgo.ts_search.parallel_neb import (  # noqa: E402
    normalize_parallel_neb_band_cap,
    run_parallel_neb_search,
)
from tests.ts_search.neb_fixtures import _gas_neb_cfg  # noqa: E402

SIMULATED_OOM = (
    "CUDA out of memory [scgo-simulated-failure]. Tried to allocate 6.43 GiB."
)


class _AnalyticDoubleWellModel(ModelInterface):
    """Smooth double-well potential along x (minima at x=±1, saddle at x=0, E_ts=1)."""

    def __init__(self, *, emit_nan: bool = False) -> None:
        super().__init__()
        self._device = torch.device("cpu")
        self._dtype = torch.float64
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self.emit_nan = emit_nan
        self.max_batch_atoms_seen = 0

    def forward(self, state: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        pos = state.positions
        self.max_batch_atoms_seen = max(self.max_batch_atoms_seen, int(pos.shape[0]))
        x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
        atom_e = (x**2 - 1.0) ** 2 + 2.0 * (y**2 + z**2)
        energy = torch.zeros(
            state.n_systems, dtype=pos.dtype, device=pos.device
        ).index_add(0, state.system_idx, atom_e)
        if self.emit_nan:
            forces = torch.full_like(pos, float("nan"))
        else:
            fx = -4.0 * x * (x**2 - 1.0)
            fy = -4.0 * y
            fz = -4.0 * z
            forces = torch.stack([fx, fy, fz], dim=1)
        return {"energy": energy, "forces": forces}


class _FakeCalcRaises:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def get_forces(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise self._exc


class _FakeRelaxer:
    def __init__(self, relaxed_atoms_results: list[Atoms]) -> None:
        self._results = [(0.0, a) for a in relaxed_atoms_results]

    def relax_batch(
        self, atoms_list: list[Atoms], steps: int = 0
    ) -> list[tuple[float, Atoms]]:
        _ = atoms_list, steps
        return self._results


def _make_images(n: int = 3) -> list[Atoms]:
    return [Atoms("Pt", positions=[[0, 0, 0]]) for _ in range(n)]


def _double_well_band(*, y_offset: float = 0.25, n_images: int = 5) -> list[Atoms]:
    xs = np.linspace(-1.0, 1.0, n_images)
    return [
        Atoms(
            "H",
            positions=[[float(x), float(y_offset * (1.0 - x**2)), 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        for x in xs
    ]


def test_neb_run_config_builds_with_all_required_fields() -> None:
    """Fixture helper supplies every required ``NebRunConfig`` field for gas defaults."""
    cfg = _gas_neb_cfg()
    assert cfg.neb_prescreen_clash_distance == CLASH_HARD_CAP_FACTOR
    assert cfg.min_saddle_prominence == 0.05
    assert cfg.neb_max_spurious_barrier == 8.0


def test_neb_run_config_surface_override_uses_surface_defaults() -> None:
    """Switching system_type picks surface-family required-field defaults."""
    cfg = _gas_neb_cfg(system_type="surface_cluster")
    assert cfg.neb_prescreen_clash_distance == CLASH_HARD_CAP_FACTOR
    assert cfg.min_saddle_prominence == 0.05
    assert cfg.neb_max_spurious_barrier == 12.0


def test_forces_from_relaxer_handles_attributeerror_from_calc() -> None:
    images = _make_images(3)
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    bad_calc: Any = _FakeCalcRaises(AttributeError("no forces"))
    relaxed.calc = bad_calc

    relaxer = _FakeRelaxer([relaxed] * len(images))
    with pytest.raises(SCGORuntimeError, match="did not return forces"):
        _forces_from_relaxer(relaxer, images)


def test_forces_from_relaxer_handles_notimplementederror_from_calc() -> None:
    images = _make_images(2)
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    bad_calc: Any = _FakeCalcRaises(NotImplementedError("not implemented"))
    relaxed.calc = bad_calc

    relaxer = _FakeRelaxer([relaxed] * len(images))
    with pytest.raises(SCGORuntimeError, match="did not return forces"):
        _forces_from_relaxer(relaxer, images)


def test_attach_singlepoint_propagates_unexpected_exceptions() -> None:
    target = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    bad_calc: Any = _FakeCalcRaises(ValueError("boom"))
    relaxed.calc = bad_calc

    with pytest.raises(ValueError, match="boom"):
        attach_singlepoint_from_relax_output(target, 0.0, relaxed, require_forces=True)


def test_stage2_step_budget_is_the_serial_remainder() -> None:
    assert neb_stage2_step_budget(100, 10) == 90
    assert neb_stage2_step_budget(4, 10) == 1


def test_normalize_parallel_neb_band_cap() -> None:
    assert normalize_parallel_neb_band_cap(None) is None
    assert normalize_parallel_neb_band_cap(0) is None
    assert normalize_parallel_neb_band_cap(-2) is None
    assert normalize_parallel_neb_band_cap(4) == 4


def test_relax_neb_bands_converges_double_well_single_and_two_stage() -> None:
    """Native CPU ``relax_neb_bands`` locates the exact saddle at (0,0,0), E=1.0."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(),
        device="cpu",
        dtype=torch.float64,
    )
    band_a = _double_well_band(y_offset=0.05)
    band_b = _double_well_band(y_offset=0.45)

    outs = relaxer.relax_neb_bands(
        [band_a, band_b],
        fmax=1e-3,
        max_steps=160,
        spring_constant=0.5,
        climb=True,
        two_stage=[False, True],
    )
    assert len(outs) == 2
    for out in outs:
        assert out.converged is True
        assert out.failed is False
        assert out.error is None
        assert out.final_fmax is not None and out.final_fmax < 1e-3
        assert out.steps_taken > 0
        assert out.force_calls > out.steps_taken
        max_idx = int(np.argmax(out.energies))
        assert max_idx == 2
        assert out.energies[max_idx] == pytest.approx(1.0, abs=1e-4)
        np.testing.assert_allclose(
            out.images[max_idx].get_positions()[0], [0.0, 0.0, 0.0], atol=2e-3
        )
        np.testing.assert_allclose(
            out.images[0].get_positions()[0], [-1.0, 0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            out.images[-1].get_positions()[0], [1.0, 0.0, 0.0], atol=1e-12
        )


def test_relax_neb_bands_honors_max_concurrent_bands_and_atom_budget() -> None:
    """InFlightAutoBatcher caps active atoms when max_concurrent_bands / max_batch_atoms are set."""
    model = _AnalyticDoubleWellModel()
    relaxer = TorchSimBatchRelaxer(model=model, device="cpu", dtype=torch.float64)
    bands = [_double_well_band(y_offset=0.1 * (i + 1)) for i in range(4)]

    outs = relaxer.relax_neb_bands(
        bands,
        fmax=1e-3,
        max_steps=30,
        spring_constant=0.5,
        climb=False,
        max_concurrent_bands=2,
    )
    assert len(outs) == 4
    assert model.max_batch_atoms_seen <= 10


def test_relax_neb_bands_preserves_fixatoms_and_fixbondlengths() -> None:
    """FixAtoms and FixBondLengths attached to input band images hold throughout NEB."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(), device="cpu", dtype=torch.float64
    )
    band: list[Atoms] = []
    for x in (-1.0, -0.3, 0.4, 1.0):
        atoms = Atoms(
            "H3",
            positions=[
                [0.5, 0.5, 0.0],
                [x, 0.25 * (1.0 - x**2), 0.0],
                [x, 0.25 * (1.0 - x**2), 0.8],
            ],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(1, 2)])])
        band.append(atoms)

    [out] = relaxer.relax_neb_bands(
        [band], fmax=1e-3, max_steps=40, spring_constant=0.5, climb=True
    )
    assert not out.failed
    for img in out.images:
        np.testing.assert_allclose(img.positions[0], [0.5, 0.5, 0.0], atol=1e-10)
        assert float(img.get_distance(1, 2)) == pytest.approx(0.8, abs=1e-6)


def test_relax_neb_bands_marks_nonfinite_forces_failed() -> None:
    """Non-finite PES forces retire the band cleanly and mark failed=True."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(emit_nan=True),
        device="cpu",
        dtype=torch.float64,
    )
    [out] = relaxer.relax_neb_bands(
        [_double_well_band()], fmax=0.05, max_steps=5, spring_constant=0.1
    )
    assert out.failed is True
    assert out.converged is False
    assert out.error is not None and "non-finite" in out.error.lower()


def test_relax_neb_bands_validates_inputs() -> None:
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(), device="cpu", dtype=torch.float64
    )
    assert relaxer.relax_neb_bands([], fmax=0.05, max_steps=5) == []
    a = Atoms("H", positions=[[0, 0, 0]], cell=[10, 10, 10])
    with pytest.raises(SCGOValidationError, match="at least 3 images"):
        relaxer.relax_neb_bands([[a, a.copy()]], fmax=0.05, max_steps=5)
    with pytest.raises(SCGOValidationError, match="two_stage length"):
        relaxer.relax_neb_bands(
            [_double_well_band()], fmax=0.05, max_steps=5, two_stage=[True, False]
        )


def test_relax_neb_bands_recovers_from_cuda_oom_by_splitting_bands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When same-batch retry still OOMs, relax_neb_bands splits the band list in half."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(), device="cpu", dtype=torch.float64
    )
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory",
        lambda **_k: "released",
    )
    orig_once = relaxer._relax_neb_subset_once
    attempt_sizes: list[int] = []

    def _oom_above_one_band(
        bands: list[list[Atoms]], **kw: Any
    ) -> list[NebBandRelaxOutput]:
        attempt_sizes.append(len(bands))
        if len(bands) > 1:
            raise RuntimeError(SIMULATED_OOM)
        return orig_once(bands, **kw)

    monkeypatch.setattr(relaxer, "_relax_neb_subset_once", _oom_above_one_band)
    outs = relaxer.relax_neb_bands(
        [_double_well_band(y_offset=0.1), _double_well_band(y_offset=0.2)],
        fmax=1e-2,
        max_steps=50,
    )
    assert attempt_sizes == [2, 2, 1, 1]
    assert len(outs) == 2
    assert all(not out.failed and out.converged for out in outs)


def test_evaluate_bands_single_point_fuses_all_bands_in_order() -> None:
    """evaluate_bands_single_point dispatches one fused relax_batch(steps=0) and preserves order."""
    counter = itertools.count()
    bands = [
        [
            Atoms("Cu2", positions=[[float(next(counter)), 0.0, 0.0], [2.4, 0.0, 0.0]])
            for _ in range(3)
        ]
        for _ in range(4)
    ]
    calls: list[int] = []

    class _RecordingRelaxer:
        def relax_batch(
            self, atoms_list: list[Atoms], steps: int = 0
        ) -> list[tuple[float, Atoms]]:
            assert steps == 0
            calls.append(len(atoms_list))
            out = []
            for a in atoms_list:
                ra = a.copy()
                ra.arrays["forces"] = np.zeros((len(a), 3))
                out.append((float(a.get_positions()[0, 0]), ra))
            return out

    result = evaluate_bands_single_point(bands, _RecordingRelaxer())
    assert calls == [12]
    assert [e for band in result for e in band] == [float(i) for i in range(12)]
    assert all(_image_has_cached_forces(img) for band in bands for img in band)


def test_run_parallel_neb_forwards_bond_tolerance_to_interpolate(
    cu3_triangle: Atoms, cu3_linear: Atoms, tmp_path: Path
) -> None:
    """The parallel runner forwards ``neb_interpolation_bond_tolerance_a``."""
    neb_cfg = _gas_neb_cfg(
        neb_prescreen_clash_distance=1.0,
        neb_interpolation_bond_tolerance_a=0.37,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
    )
    captured: dict[str, Any] = {}

    def _fake_interpolate(a1: Atoms, a2: Atoms, **kwargs: Any) -> list[Atoms]:
        captured.update(kwargs)
        return [a1.copy(), a1.copy(), a2.copy()]

    class _StubRelaxer:
        def relax_neb_bands(
            self, bands: list[list[Atoms]], **_kw: Any
        ) -> list[NebBandRelaxOutput]:
            return [
                NebBandRelaxOutput(
                    images=[img.copy() for img in band],
                    energies=[0.0] * len(band),
                    converged=False,
                    final_fmax=0.2,
                    steps_taken=1,
                    force_calls=2,
                )
                for band in bands
            ]

    stub_relaxer: Any = _StubRelaxer()
    with (
        patch(
            "scgo.ts_search.parallel_neb.prepare_neb_endpoints",
            side_effect=lambda a, b, _cfg: (a.copy(), b.copy()),
        ),
        patch(
            "scgo.ts_search.parallel_neb.interpolate_path",
            side_effect=_fake_interpolate,
        ),
        patch("scgo.ts_search.parallel_neb.validate_initial_neb_path"),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.neb_execution.save_neb_result"),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            [(0.0, cu3_triangle), (0.5, cu3_linear)],
            neb_cfg=neb_cfg,
            run_dir=tmp_path,
            rng=None,
            relaxer=stub_relaxer,
            verbosity=0,
        )

    assert results
    assert captured["neb_interpolation_bond_tolerance_a"] == pytest.approx(0.37)


def test_parallel_neb_hard_fail_skips_finalize(tmp_path: Path) -> None:
    """Converged output reaches finalize; hard-failed output skips finalize."""
    a = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]], cell=[12, 12, 12])
    b = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]], cell=[12, 12, 12])
    minima = [(-1.0, a.copy()), (-0.9, b.copy())]
    cfg = _gas_neb_cfg(
        neb_steps=10,
        neb_climb=True,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        neb_prescreen_clash_distance=0.4,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
        allow_cluster_fragmentation=True,
    )

    ok_relaxer = MagicMock()
    ok_relaxer.relax_neb_bands.return_value = [
        NebBandRelaxOutput(
            images=[a.copy(), a.copy(), b.copy()],
            energies=[-1.0, -0.4, -0.9],
            converged=True,
            final_fmax=0.01,
            steps_taken=8,
            force_calls=10,
            failed=False,
            error=None,
        )
    ]

    def _fake_finalize_ok(res: dict[str, Any], _imgs: Any, **_k: Any) -> None:
        res["status"] = "success"

    with (
        patch(
            "scgo.ts_search.neb_execution._finalize_neb_result",
            side_effect=_fake_finalize_ok,
        ) as fin_ok,
        patch("scgo.ts_search.neb_execution.save_neb_result"),
    ):
        results, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "case_ok",
            rng=None,
            relaxer=ok_relaxer,
            verbosity=0,
        )
    assert fin_ok.call_count == 1
    assert results[0]["neb_converged"] is True
    assert results[0]["error"] is None
    assert results[0]["status"] == "success"

    fail_relaxer = MagicMock()
    fail_relaxer.relax_neb_bands.return_value = [
        NebBandRelaxOutput(
            images=[a.copy(), a.copy(), b.copy()],
            energies=[-1.0, -0.4, -0.9],
            converged=False,
            final_fmax=float("nan"),
            steps_taken=1,
            force_calls=2,
            failed=True,
            error="NEB forces are non-finite (fmax=nan)",
        )
    ]
    with (
        patch("scgo.ts_search.neb_execution._finalize_neb_result") as fin_fail,
        patch("scgo.ts_search.neb_execution.save_neb_result"),
    ):
        results2, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "case_fail",
            rng=None,
            relaxer=fail_relaxer,
            verbosity=0,
        )
    assert fin_fail.call_count == 0
    assert results2[0]["status"] == "failed"
    assert results2[0]["neb_converged"] is False

    with (
        patch(
            "scgo.ts_search.neb_execution._finalize_neb_result",
            side_effect=SCGOValidationError("bad band endpoint"),
        ),
        patch("scgo.ts_search.neb_execution.save_neb_result"),
    ):
        results3, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "case_val_err",
            rng=None,
            relaxer=ok_relaxer,
            verbosity=0,
        )
    assert results3[0]["status"] == "failed"
    assert results3[0]["neb_converged"] is False
    assert "bad band endpoint" in str(results3[0]["error"])


def test_relax_neb_bands_validation_moiety_unwrap_and_oom_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise relax_neb_bands parameter validation, moiety MIC unwrap, max_steps=0, and single-band OOM."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(),
        device="cpu",
        dtype=torch.float64,
        init_kwargs={"cell_filter": None, "scalar_pressure": 0.0, "dt_start": 0.05},
        optimizer_kwargs={"dt_max": 0.2},
        runner_kwargs={"steps_between_swaps": 2},
    )
    band = _double_well_band(n_images=3)
    assert relaxer.relax_neb_bands([], fmax=0.05, max_steps=2) == []

    with pytest.raises(SCGOValidationError, match="fmax"):
        relaxer.relax_neb_bands([band], fmax=0.0, max_steps=2)
    with pytest.raises(SCGOValidationError, match="spring_constant"):
        relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2, spring_constant=-0.1)
    with pytest.raises(SCGOValidationError, match="at least 3 images"):
        relaxer.relax_neb_bands([band[:2]], fmax=0.05, max_steps=2)
    with pytest.raises(SCGOValidationError, match="atom count or atomic numbers"):
        relaxer.relax_neb_bands(
            [[Atoms("H"), Atoms("H"), Atoms("H2")]], fmax=0.05, max_steps=2
        )
    with pytest.raises(SCGOValidationError, match="two_stage length"):
        relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2, two_stage=[True, False])

    # Periodic moiety-breaks-MIC unwrap shifts fixed slab atoms across PBC while leaving mobile atoms intact.
    p0 = Atoms(
        "H2", positions=[[0.2, 0.0, 0.0], [1.5, 0.0, 0.0]], cell=[4, 4, 4], pbc=True
    )
    p1 = Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]], cell=[4, 4, 4], pbc=True
    )
    p2 = Atoms(
        "H2", positions=[[3.8, 0.0, 0.0], [1.9, 0.0, 0.0]], cell=[4, 4, 4], pbc=True
    )
    p2.info["scgo_moiety_breaks_mic"] = True
    unwrapped_no_fix = relaxer._unwrap_periodic_neb_band([p0, p1, p2])
    assert unwrapped_no_fix[-1].positions[0, 0] == pytest.approx(3.8)
    for img in (p0, p1, p2):
        img.set_constraint(FixAtoms(indices=[0]))
    unwrapped_fix = relaxer._unwrap_periodic_neb_band([p0, p1, p2])
    assert unwrapped_fix[-1].positions[0, 0] == pytest.approx(-0.2)
    assert unwrapped_fix[-1].positions[1, 0] == pytest.approx(1.9)

    [sp_out] = relaxer.relax_neb_bands(
        [[p0, p1, p2]], fmax=0.05, max_steps=0, spring_constant=0.1, climb=False
    )
    assert sp_out.steps_taken == 0 and len(sp_out.energies) == 3
    [capped_out] = relaxer.relax_neb_bands(
        [band],
        fmax=0.05,
        max_steps=2,
        spring_constant=0.1,
        climb=False,
        max_batch_atoms=10,
    )
    assert capped_out.steps_taken >= 1

    monkeypatch.setattr(
        relaxer,
        "_relax_neb_subset_once",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unexpected failure")),
    )
    with pytest.raises(RuntimeError, match="unexpected failure"):
        relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2)

    monkeypatch.setattr(
        relaxer,
        "_relax_neb_subset_once",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError(SIMULATED_OOM)),
    )
    [oom_out] = relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2)
    assert oom_out.failed is True
    assert SIMULATED_OOM in str(oom_out.error)


def test_two_stage_partial_nan_slices_surviving_bands_directly_into_stage2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surviving Stage-1 bands proceed directly to Stage 2 without restarting from step 0."""
    relaxer = TorchSimBatchRelaxer(
        model=_AnalyticDoubleWellModel(),
        device="cpu",
        dtype=torch.float64,
        init_kwargs={"cell_filter": None, "scalar_pressure": 0.0, "dt_start": 0.05},
        optimizer_kwargs={"dt_max": 0.2},
        runner_kwargs={"steps_between_swaps": 2},
    )
    band_bad = _double_well_band(n_images=3)
    band_good = _double_well_band(n_images=3)

    calls: list[tuple[int, bool, float]] = []

    def _fake_run_neb_stage(
        state_in: Any,
        *,
        n_bands: int,
        band_atoms: Any,
        fmax: float,
        stage_max_steps: Any,
        spring_constant: Any,
        climb: bool,
        band_caps: Any,
        max_concurrent_bands: Any,
        max_batch_atoms: Any,
    ) -> tuple[Any, list[int]]:
        _ = (
            band_atoms,
            stage_max_steps,
            spring_constant,
            band_caps,
            max_concurrent_bands,
            max_batch_atoms,
        )
        calls.append((int(n_bands), bool(climb), float(fmax)))
        st_out = relaxer._ts.SimState.from_state(state_in)
        if not climb:
            assert int(n_bands) == 2
            pos = st_out.positions.clone()
            pos[1, :] = float("nan")
            pos[4, 0] = 0.12345
            st_out.positions = pos
            forces = torch.full_like(pos, 0.2)
            forces[1, :] = float("nan")
            st_out.forces = forces
            st_out.energy = torch.tensor(
                [0.0, float("nan"), 0.0, 0.0, 0.4, 0.0],
                dtype=pos.dtype,
                device=pos.device,
            )
            return st_out, [12, 12]
        assert int(n_bands) == 1
        assert float(st_out.positions[1, 0]) == pytest.approx(0.12345)
        st_out.forces = torch.zeros_like(st_out.positions)
        st_out.energy = torch.tensor(
            [0.0, 0.35, 0.0],
            dtype=st_out.positions.dtype,
            device=st_out.positions.device,
        )
        return st_out, [18]

    monkeypatch.setattr(relaxer, "_run_neb_stage", _fake_run_neb_stage)
    outputs = relaxer.relax_neb_bands(
        [band_bad, band_good],
        fmax=0.05,
        max_steps=90,
        spring_constant=0.2,
        climb=True,
        two_stage=True,
    )
    assert len(calls) == 2
    assert calls[0][0] == 2 and calls[0][1] is False
    assert calls[1][0] == 1 and calls[1][1] is True
    assert outputs[0].failed is True
    assert outputs[1].failed is False
    assert outputs[1].converged is True
    assert outputs[1].steps_taken == 30
