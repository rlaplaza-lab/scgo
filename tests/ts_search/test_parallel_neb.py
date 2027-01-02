"""Tests for native TorchSim parallel NEB optimization, CPU unit checks, and search orchestration."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLengths

from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from scgo.calculators.torchsim_neb import NebBandRelaxOutput, unwrap_periodic_neb_band
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.ts_search.neb_checkpoint import attach_singlepoint_from_relax_output
from scgo.ts_search.neb_endpoints import prepare_neb_endpoints
from scgo.ts_search.neb_execution import prescreen_band_energies_batch
from scgo.ts_search.neb_interpolation import (
    _forces_from_relaxer,
    _image_has_cached_forces,
    evaluate_bands_single_point,
    interpolate_path,
    neb_stage2_step_budget,
    validate_initial_neb_path,
)
from scgo.ts_search.parallel_neb import run_parallel_neb_search
from tests.ts_search.neb_fixtures import (
    SIMULATED_OOM,
    StubNebRelaxer,
    _gas_neb_cfg,
    pt_slab,
)


def _make_stub_parallel_relaxer() -> StubNebRelaxer:
    return StubNebRelaxer(
        sp_energy=lambda a: float(np.sum(a.get_positions() ** 2)),
        endpoint_energy=0.0,
        interior_energy=0.5,
        final_fmax=0.01,
        steps_taken=3,
        force_calls=4,
        assert_steps_zero=True,
    )


def _make_double_well_relaxer(
    *, emit_nan: bool = False, **extra_kwargs: Any
) -> tuple[Any, Any, Any]:
    """Build a CPU ``TorchSimBatchRelaxer`` backed by a smooth analytic double-well model."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from torch_sim.models.interface import ModelInterface

    class _AnalyticDoubleWellModel(ModelInterface):
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_forces = True
            self._compute_stress = False
            self._memory_scales_with = "n_atoms"
            self.emit_nan = emit_nan
            self.max_batch_atoms_seen = 0

        def forward(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            pos = state.positions
            self.max_batch_atoms_seen = max(
                self.max_batch_atoms_seen, int(pos.shape[0])
            )
            x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
            atom_e = (x**2 - 1.0) ** 2 + 2.0 * (y**2 + z**2)
            energy = torch.zeros(
                state.n_systems, dtype=pos.dtype, device=pos.device
            ).index_add(0, state.system_idx, atom_e)
            if self.emit_nan:
                forces = torch.full_like(pos, float("nan"))
            else:
                forces = torch.stack(
                    [-4.0 * x * (x**2 - 1.0), -4.0 * y, -4.0 * z], dim=1
                )
            return {"energy": energy, "forces": forces}

    model = _AnalyticDoubleWellModel()
    relaxer = TorchSimBatchRelaxer(
        model=model, device="cpu", dtype=torch.float64, **extra_kwargs
    )
    return torch, model, relaxer


def _double_well_band(*, y_offset: float = 0.25, n_images: int = 5) -> list[Atoms]:
    return [
        Atoms(
            "H",
            positions=[[float(x), float(y_offset * (1.0 - x**2)), 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        for x in np.linspace(-1.0, 1.0, n_images)
    ]


class _FakeCalcRaises:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def get_forces(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise self._exc


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
class TestNativeParallelNEB:
    """GPU MACE tests for ``TorchSimBatchRelaxer.relax_neb_bands``."""

    @pytest.mark.slow
    def test_parallel_neb_basic_run(self, cu3_triangle, cu3_linear, cu3_bent):
        relaxer = TorchSimBatchRelaxer(
            device="cuda",
            mace_model_name="mace_matpes_0",
            force_tol=0.1,
            max_steps=100,
            autobatcher=True,
        )
        bands = [
            interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="idpp"),
            interpolate_path(cu3_triangle, cu3_bent, n_images=3, method="linear"),
            interpolate_path(cu3_linear, cu3_bent, n_images=3, method="idpp"),
        ]
        results = relaxer.relax_neb_bands(
            bands, fmax=0.5, max_steps=50, spring_constant=0.1, climb=False
        )
        assert len(results) == 3
        for out in results:
            assert not out.failed and out.steps_taken > 0
            assert out.force_calls > out.steps_taken
            assert out.final_fmax is not None and np.isfinite(out.final_fmax)
            assert len(out.images) == 5 and len(out.energies) == 5

    @pytest.mark.slow
    def test_parallel_neb_single_step_and_partial_convergence(
        self, cu3_triangle, cu3_linear, cu3_bent
    ):
        relaxer = TorchSimBatchRelaxer(
            device="cuda", mace_model_name="mace_matpes_0", force_tol=0.1, max_steps=100
        )
        bands = [
            interpolate_path(cu3_triangle, cu3_linear, n_images=5, method="idpp"),
            interpolate_path(cu3_linear, cu3_bent, n_images=5, method="idpp"),
        ]
        one_step = relaxer.relax_neb_bands(
            bands, fmax=1e-6, max_steps=1, spring_constant=0.1
        )
        assert [out.steps_taken for out in one_step] == [1, 1]
        assert all(not out.failed for out in one_step)

        loose = relaxer.relax_neb_bands(
            bands, fmax=2.0, max_steps=100, spring_constant=0.1
        )
        assert all(out.converged and out.error is None for out in loose)


def test_degenerate_swapped_tet_pair_rejected_before_neb(
    ir4_tetrahedron, ir4_tetrahedron_atom_swapped
):
    images = interpolate_path(
        ir4_tetrahedron, ir4_tetrahedron_atom_swapped, n_images=3, method="idpp"
    )
    for img in images[1:-1]:
        assert np.allclose(img.positions, images[0].positions, atol=1e-6)
    with pytest.raises(SCGOValidationError, match="degenerate"):
        validate_initial_neb_path(images)


def test_prepare_neb_endpoints_attaches_slab_fixatoms():
    slab, n_slab, z_top = pt_slab(size=(2, 2, 2), element="Cu")
    z0 = z_top + 2.0
    atoms_a = slab.copy() + Atoms("Cu2", positions=[[1.0, 1.0, z0], [3.0, 1.0, z0]])
    atoms_b = slab.copy() + Atoms("Cu2", positions=[[1.5, 1.5, z0], [3.5, 1.5, z0]])
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    neb_cfg = _gas_neb_cfg(
        system_type="surface_cluster",
        surface_config=cfg,
        n_slab=n_slab,
        neb_align_endpoints=False,
    )
    react, prod = prepare_neb_endpoints(atoms_a, atoms_b, neb_cfg)
    assert any(isinstance(c, FixAtoms) for c in react.constraints)
    assert any(isinstance(c, FixAtoms) for c in prod.constraints)
    assert react is not atoms_a and prod is not atoms_b


def test_run_parallel_neb_search_skips_invalid_pair(tmp_path, cu3_triangle, cu3_linear):
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear)]
    with (
        patch(
            "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
            side_effect=SCGOValidationError("bad structure"),
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
            return_value=_make_stub_parallel_relaxer(),
        ),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1)], minima, neb_cfg=_gas_neb_cfg(), run_dir=tmp_path, rng=None
        )
    assert len(results) == 1
    assert results[0]["status"] == "skipped"
    assert "bad structure" in str(results[0].get("error", ""))


def test_run_parallel_neb_preserves_batch_oom_error(tmp_path, cu3_triangle, cu3_linear):
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear)]
    relaxer = _make_stub_parallel_relaxer()
    relaxer.relax_neb_bands = lambda bands, **_kw: [  # type: ignore[method-assign]
        NebBandRelaxOutput(
            images=[img.copy() for img in band],
            energies=[],
            converged=False,
            final_fmax=None,
            steps_taken=0,
            force_calls=0,
            failed=True,
            error=SIMULATED_OOM,
        )
        for band in bands
    ]
    with patch(
        "scgo.ts_search.neb_execution._finalize_neb_result",
        MagicMock(side_effect=AssertionError("finalize must be skipped")),
    ) as finalize_mock:
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=_gas_neb_cfg(
                min_saddle_prominence=None, neb_max_spurious_barrier=None
            ),
            run_dir=tmp_path,
            rng=None,
            relaxer=relaxer,
        )
    assert len(results) == 1
    assert results[0]["status"] == "failed" and results[0]["neb_converged"] is False
    assert SIMULATED_OOM in str(results[0].get("error", ""))
    finalize_mock.assert_not_called()


def test_parallel_climb_selects_single_vs_two_stage_from_idpp_profile(
    tmp_path, cu3_triangle, cu3_linear
):
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (0.0, cu3_linear.copy())]
    relaxer = _make_stub_parallel_relaxer()
    profiles = [[0.0, 0.1, 0.2, 0.3, 1.0], [0.0, 0.5, 1.6, 0.4, 0.0]]
    with (
        patch(
            "scgo.ts_search.neb_execution.evaluate_bands_single_point",
            return_value=profiles,
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.neb_checkpoint.save_neb_result", MagicMock()),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (0, 2)],
            minima,
            neb_cfg=_gas_neb_cfg(
                system_type="gas_cluster_adsorbate",
                neb_steps=20,
                neb_climb=True,
                max_endpoint_mismatch=1.25,
            ),
            run_dir=tmp_path,
            rng=None,
            relaxer=relaxer,
        )
    assert len(results) == 2 and len(relaxer.neb_calls) == 1
    assert relaxer.neb_calls[0]["climb"] is True
    assert relaxer.neb_calls[0]["two_stage"] == [False, True]
    assert relaxer.neb_calls[0]["max_steps"] == 20


def test_run_parallel_neb_batches_single_screen_and_forwards_caps(
    tmp_path, cu3_triangle, cu3_linear
):
    minima = [
        (0.0, cu3_triangle),
        (1.0, cu3_linear),
        (2.0, cu3_triangle),
        (3.0, cu3_linear),
    ]
    pairs = [(0, 1), (1, 2), (2, 3)]
    images_per_band = len(
        interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="linear")
    )
    relaxer = _make_stub_parallel_relaxer()
    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch(
            "scgo.ts_search.neb_execution.validate_initial_neb_energy_profile",
            MagicMock(),
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.neb_checkpoint.save_neb_result", MagicMock()),
    ):
        run_parallel_neb_search(
            pairs,
            minima,
            neb_cfg=_gas_neb_cfg(
                neb_n_images=3,
                max_endpoint_mismatch=1.25,
                parallel_neb_max_batch_atoms=4000,
            ),
            run_dir=tmp_path,
            rng=None,
            parallel_neb_max_bands=2,
            relaxer=relaxer,
        )
    assert relaxer.sp_batch_sizes == [len(pairs) * images_per_band]
    assert len(relaxer.neb_calls) == 1
    assert relaxer.neb_calls[0]["max_concurrent_bands"] == 2
    assert relaxer.neb_calls[0]["max_batch_atoms"] == 4000


def test_run_parallel_neb_screen_skip_records_correct_pair_indices(
    tmp_path, cu3_triangle, cu3_linear
):
    minima = [
        (0.0, cu3_triangle),
        (1.0, cu3_linear),
        (2.0, cu3_triangle),
        (3.0, cu3_linear),
    ]
    calls = {"n": 0}

    def _profile(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SCGOValidationError("synthetic energy-profile rejection")

    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch(
            "scgo.ts_search.neb_execution.validate_initial_neb_energy_profile", _profile
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.neb_checkpoint.save_neb_result", MagicMock()),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (2, 3)],
            minima,
            neb_cfg=_gas_neb_cfg(neb_n_images=3, max_endpoint_mismatch=1.25),
            run_dir=tmp_path,
            rng=None,
            relaxer=_make_stub_parallel_relaxer(),
        )
    skipped = results[0]
    assert skipped["status"] == "skipped" and skipped["pair_id"] == "0_1"
    assert skipped["minima_indices"] == [0, 1]
    assert skipped["reactant_energy"] == 0.0 and skipped["product_energy"] == 1.0


def test_run_parallel_neb_reuses_relaxer_and_timings_exclude_resumed(
    tmp_path, cu3_triangle, cu3_linear
):
    from scgo.utils.timing_report import sum_neb_seconds_from_ts_results

    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (2.0, cu3_triangle)]
    resumed_stub = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "resumed": True,
    }
    saved_timings: list[dict | None] = []
    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch(
            "scgo.ts_search.neb_checkpoint.save_neb_result",
            lambda res, *_a, **_k: saved_timings.append(res.get("timings_s")),
        ),
        patch(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", MagicMock()
        ) as relaxer_ctor,
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (1, 2)],
            minima,
            neb_cfg=_gas_neb_cfg(
                neb_n_images=3,
                max_endpoint_mismatch=None,
                min_saddle_prominence=None,
                neb_max_spurious_barrier=None,
            ),
            run_dir=tmp_path,
            rng=None,
            relaxer=_make_stub_parallel_relaxer(),
            resumed_cache={(0, 1): resumed_stub},
        )
    relaxer_ctor.assert_not_called()
    assert len(results) == 2 and len(saved_timings) == 1
    timings = saved_timings[0]
    assert timings is not None
    for key in ("total_wall_avg_s", "neb_optimization_avg_s", "cpu_non_relax_avg_s"):
        assert key in timings and timings[key] >= 0.0
    assert "neb_optimization_s" not in timings
    assert timings["total_wall_avg_s"] >= timings["neb_optimization_avg_s"]
    assert sum_neb_seconds_from_ts_results(results) == pytest.approx(
        timings["neb_optimization_avg_s"]
    )


def test_run_parallel_neb_batches_heterogeneous_step_budgets(
    tmp_path: Path, cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """Bands with distinct auto step budgets batch into one call with per-band ``max_steps``."""
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (2.0, cu3_triangle)]
    prebuilt = {
        (0, 1): interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="linear"),
        (1, 2): interpolate_path(cu3_linear, cu3_triangle, n_images=7, method="linear"),
    }
    saved_pairs: list[str] = []
    seen_max_steps: list[Any] = []
    stub = _make_stub_parallel_relaxer()
    orig_relax = stub.relax_neb_bands

    def _record_batch(bands: list[list[Atoms]], **kw: Any) -> list[NebBandRelaxOutput]:
        seen_max_steps.append(kw.get("max_steps"))
        return orig_relax(bands, **kw)

    def _mark_success(res: dict[str, Any], *_a: Any, **_k: Any) -> None:
        res["status"] = "success"

    stub.relax_neb_bands = _record_batch  # type: ignore[method-assign]
    step_budgets = iter([100, 100, 200])
    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch(
            "scgo.ts_search.parallel_neb.resolve_neb_band_params_for_cfg",
            side_effect=lambda *_args, **_kw: (3, 0.1, next(step_budgets)),
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", _mark_success),
        patch(
            "scgo.ts_search.neb_checkpoint.save_neb_result",
            lambda res, *_a, **_k: saved_pairs.append(str(res["pair_id"])),
        ),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (1, 2)],
            minima,
            neb_cfg=_gas_neb_cfg(
                neb_steps="auto",
                max_endpoint_mismatch=None,
                min_saddle_prominence=None,
                neb_max_spurious_barrier=None,
            ),
            run_dir=tmp_path,
            rng=None,
            relaxer=stub,
            prebuilt_bands=prebuilt,
        )
    assert seen_max_steps == [[100, 200]]
    assert saved_pairs == ["0_1", "1_2"]
    assert [r["status"] for r in results] == ["success", "success"]


def test_prescreen_band_energies_batch_skips_cached_images() -> None:
    """prescreen_band_energies_batch sends only uncached images to relax_batch(steps=0)."""
    imgs = [
        Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.4 + 0.2 * k, 0.0, 0.0]])
        for k in range(4)
    ]
    imgs[0].calc = SinglePointCalculator(imgs[0], energy=-2.0, forces=np.zeros((2, 3)))
    imgs[-1].calc = SinglePointCalculator(
        imgs[-1], energy=-1.5, forces=np.zeros((2, 3))
    )
    relaxer = StubNebRelaxer(sp_energy=-1.0, assert_steps_zero=True)
    band_e, _sym = prescreen_band_energies_batch(
        [imgs], lambda: relaxer, prescreen_energy=True
    )
    assert relaxer.sp_batch_sizes == [2]
    assert band_e == [[-2.0, -1.0, -1.0, -1.5]]


def test_neb_run_config_from_resolved_knobs_and_small_helpers() -> None:
    from scgo.utils.ts_runner_kwargs import NebRunConfig, resolve_ts_neb_knobs

    knobs = resolve_ts_neb_knobs("gas_cluster", {})
    cfg = NebRunConfig.from_resolved_knobs(
        knobs,
        system_type="gas_cluster",
        neb_fmax=0.01,
        neb_n_images=9,
        neb_steps=77,
        neb_climb=False,
        neb_surface_max_lattice_shift=2,
        min_saddle_prominence=None,
    )
    assert cfg.neb_fmax == pytest.approx(0.01)
    assert (cfg.neb_n_images, cfg.neb_steps, cfg.neb_climb) == (9, 77, False)
    assert cfg.neb_surface_max_lattice_shift == 2 and cfg.min_saddle_prominence is None
    assert neb_stage2_step_budget(100, 10) == 90
    assert neb_stage2_step_budget(4, 10) == 1
    assert (
        resolve_ts_neb_knobs("gas_cluster", {"parallel_neb_max_bands": None})[
            "parallel_neb_max_bands"
        ]
        is None
    )
    assert (
        resolve_ts_neb_knobs("gas_cluster", {"parallel_neb_max_bands": "auto"})[
            "parallel_neb_max_bands"
        ]
        is None
    )
    assert (
        resolve_ts_neb_knobs("gas_cluster", {"parallel_neb_max_bands": 4})[
            "parallel_neb_max_bands"
        ]
        == 4
    )
    for bad_cap in (0, -2, True, False):
        with pytest.raises(SCGOValidationError, match="parallel_neb_max_bands"):
            resolve_ts_neb_knobs("gas_cluster", {"parallel_neb_max_bands": bad_cap})


@pytest.mark.parametrize(
    "exc", [AttributeError("no forces"), NotImplementedError("not implemented")]
)
def test_forces_from_relaxer_and_attach_singlepoint_error_handling(
    exc: Exception,
) -> None:
    images = [Atoms("Pt", positions=[[0, 0, 0]]) for _ in range(2)]
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    relaxed.calc = _FakeCalcRaises(exc)  # type: ignore[assignment]

    class _FakeRel:
        def relax_batch(self, atoms_list: list[Atoms], steps: int = 0):
            return [(0.0, relaxed) for _ in atoms_list]

    with pytest.raises(SCGORuntimeError, match="did not return forces"):
        _forces_from_relaxer(_FakeRel(), images)

    relaxed.calc = _FakeCalcRaises(ValueError("boom"))  # type: ignore[assignment]
    with pytest.raises(ValueError, match="boom"):
        attach_singlepoint_from_relax_output(
            Atoms("Pt", positions=[[0, 0, 0]]), 0.0, relaxed, require_forces=True
        )


def test_relax_neb_bands_converges_double_well_and_honors_caps_and_constraints() -> (
    None
):
    """CPU ``relax_neb_bands`` converges double-well single/two-stage, honors caps and constraints."""
    pytest.importorskip("torch_sim.workflows.neb")
    _torch, model, relaxer = _make_double_well_relaxer()
    outs = relaxer.relax_neb_bands(
        [_double_well_band(y_offset=0.05), _double_well_band(y_offset=0.45)],
        fmax=1e-3,
        max_steps=160,
        spring_constant=0.5,
        climb=True,
        two_stage=[False, True],
    )
    assert len(outs) == 2
    for out in outs:
        assert out.converged and not out.failed and out.error is None
        assert out.final_fmax is not None and out.final_fmax < 1e-3
        assert out.steps_taken > 0 and out.force_calls > out.steps_taken
        max_idx = int(np.argmax(out.energies))
        assert max_idx == 2 and out.energies[max_idx] == pytest.approx(1.0, abs=1e-4)
        np.testing.assert_allclose(
            out.images[max_idx].positions[0], [0, 0, 0], atol=2e-3
        )
        np.testing.assert_allclose(out.images[0].positions[0], [-1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(out.images[-1].positions[0], [1, 0, 0], atol=1e-12)

    # Concurrency cap keeps batch atoms <= 2 bands * 5 images = 10.
    model.max_batch_atoms_seen = 0
    capped = relaxer.relax_neb_bands(
        [_double_well_band(y_offset=0.1 * (i + 1)) for i in range(4)],
        fmax=1e-3,
        max_steps=30,
        spring_constant=0.5,
        climb=False,
        max_concurrent_bands=2,
    )
    assert len(capped) == 4 and model.max_batch_atoms_seen <= 10

    # FixAtoms + FixBondLengths hold across optimization.
    c_band: list[Atoms] = []
    for x in (-1.0, -0.3, 0.4, 1.0):
        a = Atoms(
            "H3",
            positions=[
                [0.5, 0.5, 0.0],
                [x, 0.25 * (1.0 - x**2), 0.0],
                [x, 0.25 * (1.0 - x**2), 0.8],
            ],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        a.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(1, 2)])])
        c_band.append(a)
    [c_out] = relaxer.relax_neb_bands(
        [c_band], fmax=1e-3, max_steps=40, spring_constant=0.5, climb=True
    )
    assert not c_out.failed
    for img in c_out.images:
        np.testing.assert_allclose(img.positions[0], [0.5, 0.5, 0.0], atol=1e-10)
        assert float(img.get_distance(1, 2)) == pytest.approx(0.8, abs=1e-6)


def test_relax_neb_bands_nan_validation_unwrap_and_oom_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise NaN forces, parameter validation, moiety unwrap, OOM split, and error paths."""
    pytest.importorskip("torch_sim.workflows.neb")
    from scgo.calculators import torchsim_neb as _tsn

    _torch, _m_nan, nan_relaxer = _make_double_well_relaxer(emit_nan=True)
    [nan_out] = nan_relaxer.relax_neb_bands(
        [_double_well_band()], fmax=0.05, max_steps=5, spring_constant=0.1
    )
    assert nan_out.failed and not nan_out.converged
    assert nan_out.error is not None and "non-finite" in nan_out.error.lower()

    _torch, _m, relaxer = _make_double_well_relaxer(
        init_kwargs={"cell_filter": None, "scalar_pressure": 0.0, "dt_start": 0.05},
        optimizer_kwargs={"dt_max": 0.2},
        runner_kwargs={"steps_between_swaps": 2},
    )
    band = _double_well_band(n_images=3)
    assert relaxer.relax_neb_bands([], fmax=0.05, max_steps=2) == []
    for bad_bands, bad_kw, match in (
        ([band], {"fmax": 0.0, "max_steps": 2}, "fmax"),
        (
            [band],
            {"fmax": 0.05, "max_steps": 2, "spring_constant": -0.1},
            "spring_constant",
        ),
        ([band[:2]], {"fmax": 0.05, "max_steps": 2}, "at least 3 images"),
        (
            [[Atoms("H"), Atoms("H"), Atoms("H2")]],
            {"fmax": 0.05, "max_steps": 2},
            "atom count",
        ),
        (
            [band],
            {"fmax": 0.05, "max_steps": 2, "two_stage": [True, False]},
            "two_stage length",
        ),
    ):
        with pytest.raises(SCGOValidationError, match=match):
            relaxer.relax_neb_bands(bad_bands, **bad_kw)

    # Periodic moiety-breaks-MIC unwrap shifts fixed slab atoms while preserving mobile atoms.
    p0 = Atoms("H2", positions=[[0.2, 0, 0], [1.5, 0, 0]], cell=[4, 4, 4], pbc=True)
    p1 = Atoms("H2", positions=[[0.0, 0, 0], [1.7, 0, 0]], cell=[4, 4, 4], pbc=True)
    p2 = Atoms("H2", positions=[[3.8, 0, 0], [1.9, 0, 0]], cell=[4, 4, 4], pbc=True)
    p2.info["scgo_moiety_breaks_mic"] = True
    assert unwrap_periodic_neb_band([p0, p1, p2])[-1].positions[0, 0] == pytest.approx(
        3.8
    )
    for img in (p0, p1, p2):
        img.set_constraint(FixAtoms(indices=[0]))
    unw = unwrap_periodic_neb_band([p0, p1, p2])
    assert unw[-1].positions[0, 0] == pytest.approx(-0.2)
    assert unw[-1].positions[1, 0] == pytest.approx(1.9)

    # 3D-PBC slab band with n_slab > 0: unwraps x/y via MIC but NEVER wraps across vacuum z.
    slab_r = Atoms(
        "PtH",
        positions=[[0.0, 0.0, 1.0], [0.2, 0.0, 2.0]],
        cell=[4.0, 4.0, 10.0],
        pbc=[True, True, True],
    )
    slab_p = Atoms(
        "PtH",
        positions=[[0.0, 0.0, 1.0], [3.8, 0.0, 8.2]],
        cell=[4.0, 4.0, 10.0],
        pbc=[True, True, True],
    )
    unw_slab = unwrap_periodic_neb_band([slab_r, slab_p], n_slab=1)
    # x wraps across Lx=4 (3.8 -> -0.2), while z jump of +6.2 > Lz/2 stays unwrapped at 8.2.
    assert unw_slab[-1].positions[1, 0] == pytest.approx(-0.2)
    assert unw_slab[-1].positions[1, 2] == pytest.approx(8.2)
    # Matches ASE/surface effective_mic_pbc displacement identically.
    from scgo.utils.geometry_math import effective_mic_pbc, find_mic_fast

    eff_pbc = effective_mic_pbc(slab_r, n_slab=1)
    dr_ase, _ = find_mic_fast(
        slab_p.positions - slab_r.positions, slab_r.cell.array, eff_pbc
    )
    np.testing.assert_allclose(
        unw_slab[-1].positions - unw_slab[0].positions, dr_ase, atol=1e-12
    )

    [sp_out] = relaxer.relax_neb_bands(
        [[p0, p1, p2]], fmax=0.05, max_steps=0, spring_constant=0.1, climb=False
    )
    assert sp_out.steps_taken == 0 and len(sp_out.energies) == 3

    # OOM recovery splits band list in half (use default FIRE step bounds).
    _, _, oom_relaxer = _make_double_well_relaxer()
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.release_gpu_memory", lambda **_k: "released"
    )
    orig_once = _tsn.relax_neb_subset_once
    attempt_sizes: list[int] = []

    def _oom_above_one(rel: Any, bands: list[list[Atoms]], **kw: Any):
        attempt_sizes.append(len(bands))
        if len(bands) > 1:
            raise RuntimeError(SIMULATED_OOM)
        return orig_once(rel, bands, **kw)

    monkeypatch.setattr(_tsn, "relax_neb_subset_once", _oom_above_one)
    split_outs = oom_relaxer.relax_neb_bands(
        [_double_well_band(y_offset=0.1), _double_well_band(y_offset=0.2)],
        fmax=1e-2,
        max_steps=50,
    )
    assert attempt_sizes == [2, 2, 1, 1]
    assert all(not out.failed and out.converged for out in split_outs)

    monkeypatch.setattr(
        _tsn,
        "relax_neb_subset_once",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unexpected failure")),
    )
    with pytest.raises(RuntimeError, match="unexpected failure"):
        relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2)

    monkeypatch.setattr(
        _tsn,
        "relax_neb_subset_once",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError(SIMULATED_OOM)),
    )
    [oom_out] = relaxer.relax_neb_bands([band], fmax=0.05, max_steps=2)
    assert oom_out.failed and SIMULATED_OOM in str(oom_out.error)


def test_evaluate_bands_single_point_fuses_all_bands_in_order() -> None:
    counter = itertools.count()
    bands = [
        [
            Atoms("Cu2", positions=[[float(next(counter)), 0.0, 0.0], [2.4, 0.0, 0.0]])
            for _ in range(3)
        ]
        for _ in range(4)
    ]
    relaxer = StubNebRelaxer(
        sp_energy=lambda a: float(a.get_positions()[0, 0]), assert_steps_zero=True
    )
    result = evaluate_bands_single_point(bands, relaxer)
    assert relaxer.sp_batch_sizes == [12]
    assert [e for band in result for e in band] == [float(i) for i in range(12)]
    assert all(_image_has_cached_forces(img) for band in bands for img in band)


def test_run_parallel_neb_forwards_bond_tolerance_and_handles_fail_cases(
    cu3_triangle: Atoms, cu3_linear: Atoms, tmp_path: Path
) -> None:
    """Parallel runner forwards bond tolerance, skips finalize on hard fail, and catches validation errors."""
    captured: dict[str, Any] = {}

    def _fake_interp(a1: Atoms, a2: Atoms, **kw: Any) -> list[Atoms]:
        captured.update(kw)
        return [a1.copy(), a1.copy(), a2.copy()]

    with (
        patch(
            "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
            side_effect=lambda a, b, _c: (a.copy(), b.copy()),
        ),
        patch(
            "scgo.ts_search.neb_interpolation.interpolate_path",
            side_effect=_fake_interp,
        ),
        patch("scgo.ts_search.neb_interpolation.validate_initial_neb_path"),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.neb_checkpoint.save_neb_result"),
    ):
        results, _ = run_parallel_neb_search(
            [(0, 1)],
            [(0.0, cu3_triangle), (0.5, cu3_linear)],
            neb_cfg=_gas_neb_cfg(
                neb_prescreen_clash_distance=1.0,
                neb_interpolation_bond_tolerance_a=0.37,
                min_saddle_prominence=None,
                neb_max_spurious_barrier=None,
            ),
            run_dir=tmp_path / "tol",
            rng=None,
            relaxer=StubNebRelaxer(converged=False, final_fmax=0.2),
            verbosity=0,
        )
    assert results and captured["neb_interpolation_bond_tolerance_a"] == pytest.approx(
        0.37
    )

    a = Atoms("Cu2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[12, 12, 12])
    b = Atoms("Cu2", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[12, 12, 12])
    minima = [(-1.0, a.copy()), (-0.9, b.copy())]
    cfg = _gas_neb_cfg(
        neb_steps=10,
        neb_climb=True,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
        allow_cluster_fragmentation=True,
    )
    ok_rel = StubNebRelaxer(endpoint_energy=-1.0, interior_energy=-0.4, final_fmax=0.01)
    fail_rel = StubNebRelaxer(
        converged=False,
        final_fmax=float("nan"),
        failed=True,
        error="NEB forces are non-finite (fmax=nan)",
    )

    def _mark_ok(res: dict[str, Any], _imgs: Any, **_k: Any) -> None:
        res["status"] = "success"

    with (
        patch(
            "scgo.ts_search.neb_execution._finalize_neb_result", side_effect=_mark_ok
        ) as fin_ok,
        patch("scgo.ts_search.neb_checkpoint.save_neb_result"),
    ):
        r_ok, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "ok",
            rng=None,
            relaxer=ok_rel,
            verbosity=0,
        )
    assert fin_ok.call_count == 1 and r_ok[0]["status"] == "success"

    with (
        patch("scgo.ts_search.neb_execution._finalize_neb_result") as fin_fail,
        patch("scgo.ts_search.neb_checkpoint.save_neb_result"),
    ):
        r_fail, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "fail",
            rng=None,
            relaxer=fail_rel,
            verbosity=0,
        )
    assert fin_fail.call_count == 0 and r_fail[0]["status"] == "failed"

    with (
        patch(
            "scgo.ts_search.neb_execution._finalize_neb_result",
            side_effect=SCGOValidationError("bad band endpoint"),
        ),
        patch("scgo.ts_search.neb_checkpoint.save_neb_result"),
    ):
        r_val, _ = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=cfg,
            run_dir=tmp_path / "val",
            rng=None,
            relaxer=ok_rel,
            verbosity=0,
        )
    assert r_val[0]["status"] == "failed" and "bad band endpoint" in str(
        r_val[0]["error"]
    )


def test_two_stage_partial_nan_slices_surviving_bands_directly_into_stage2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surviving Stage-1 bands proceed directly to Stage 2 without restarting from step 0."""
    from scgo.calculators import torchsim_neb as _tsn

    torch, _m, relaxer = _make_double_well_relaxer(
        init_kwargs={"cell_filter": None, "scalar_pressure": 0.0, "dt_start": 0.05},
        optimizer_kwargs={"dt_max": 0.2},
        runner_kwargs={"steps_between_swaps": 2},
    )
    calls: list[tuple[int, bool]] = []

    def _fake_run_neb_stage(rel, state_in, *, n_bands, climb, **_kw):
        calls.append((int(n_bands), bool(climb)))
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

    monkeypatch.setattr(_tsn, "run_neb_stage", _fake_run_neb_stage)
    outputs = relaxer.relax_neb_bands(
        [_double_well_band(n_images=3), _double_well_band(n_images=3)],
        fmax=0.05,
        max_steps=90,
        spring_constant=0.2,
        climb=True,
        two_stage=True,
    )
    assert calls == [(2, False), (1, True)]
    assert outputs[0].failed is True
    assert outputs[1].failed is False and outputs[1].converged is True
    assert outputs[1].steps_taken == 30


def test_run_parallel_neb_isolates_first_group_error_and_escalates_all_failed(
    tmp_path: Path, cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """When a parallel NEB batch raises a non-OOM RuntimeError, all-attempted failure escalates."""
    from scgo.exceptions import SCGORuntimeError

    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (2.0, cu3_triangle)]
    prebuilt = {
        (0, 1): interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="linear"),
        (1, 2): interpolate_path(cu3_linear, cu3_triangle, n_images=7, method="linear"),
    }
    stub_all_fail = _make_stub_parallel_relaxer()
    stub_all_fail.relax_neb_bands = lambda *_a, **_k: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("all groups failed")
    )
    step_budgets2 = iter([100, 100, 200])
    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch(
            "scgo.ts_search.parallel_neb.resolve_neb_band_params_for_cfg",
            side_effect=lambda *_args, **_kw: (3, 0.1, next(step_budgets2)),
        ),
        pytest.raises(SCGORuntimeError, match="all groups failed"),
    ):
        run_parallel_neb_search(
            [(0, 1), (1, 2)],
            minima,
            neb_cfg=_gas_neb_cfg(
                neb_steps="auto",
                max_endpoint_mismatch=None,
                min_saddle_prominence=None,
                neb_max_spurious_barrier=None,
            ),
            run_dir=tmp_path / "all_fail",
            rng=None,
            relaxer=stub_all_fail,
            prebuilt_bands=prebuilt,
        )


def test_run_parallel_neb_isolates_single_poisoned_band_from_healthy_band(
    tmp_path: Path, cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """A non-OOM RuntimeError in one band splits the wave so healthy bands still succeed."""
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (2.0, cu3_triangle)]
    prebuilt = {
        (0, 1): interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="linear"),
        (1, 2): interpolate_path(cu3_linear, cu3_triangle, n_images=7, method="linear"),
    }
    stub = _make_stub_parallel_relaxer()
    orig_relax = stub.relax_neb_bands

    def _fail_short_band(
        bands: list[list[Atoms]], **kw: Any
    ) -> list[NebBandRelaxOutput]:
        if any(len(b) == 5 for b in bands):
            raise RuntimeError("poisoned 5-image band")
        return orig_relax(bands, **kw)

    def _mark_success(res: dict[str, Any], *_a: Any, **_k: Any) -> None:
        res["status"] = "success"

    stub.relax_neb_bands = _fail_short_band  # type: ignore[method-assign]
    saved_pairs: list[str] = []
    with (
        patch(
            "scgo.ts_search.neb_interpolation.validate_initial_neb_path", MagicMock()
        ),
        patch("scgo.ts_search.neb_execution._finalize_neb_result", _mark_success),
        patch(
            "scgo.ts_search.neb_checkpoint.save_neb_result",
            lambda res, *_a, **_k: saved_pairs.append(str(res["pair_id"])),
        ),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (1, 2)],
            minima,
            neb_cfg=_gas_neb_cfg(
                neb_steps=20,
                max_endpoint_mismatch=None,
                min_saddle_prominence=None,
                neb_max_spurious_barrier=None,
            ),
            run_dir=tmp_path,
            rng=None,
            relaxer=stub,
            prebuilt_bands=prebuilt,
        )
    by_pid = {str(r["pair_id"]): r for r in results}
    assert by_pid["0_1"]["status"] == "failed"
    assert "poisoned 5-image band" in str(by_pid["0_1"]["error"])
    assert by_pid["1_2"]["status"] == "success"
    assert "1_2" in saved_pairs
