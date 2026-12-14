"""Tests for native TorchSim parallel NEB optimization and search orchestration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from scgo.calculators.torchsim_helpers import NebBandRelaxOutput, TorchSimBatchRelaxer
from scgo.metadata.atoms import set_tags
from scgo.ts_search.neb_endpoints import prepare_neb_endpoints
from scgo.ts_search.parallel_neb import run_parallel_neb_search
from scgo.ts_search.transition_state import (
    interpolate_path,
    neb_max_atom_force,
    validate_initial_neb_path,
)
from tests.ts_search.neb_fixtures import _gas_neb_cfg

SIMULATED_OOM = (
    "CUDA out of memory [scgo-simulated-failure]. Tried to allocate 6.43 GiB."
)


class _StubParallelRelaxer:
    """Relaxer stub recording single-point and ``relax_neb_bands`` calls."""

    def __init__(self) -> None:
        self.sp_calls = 0
        self.sp_batch_sizes: list[int] = []
        self.neb_calls: list[dict] = []

    def relax_batch(self, atoms_list, steps=0):
        assert steps == 0
        self.sp_calls += 1
        self.sp_batch_sizes.append(len(atoms_list))
        out = []
        for a in atoms_list:
            ra = a.copy()
            ra.arrays["forces"] = np.zeros((len(a), 3))
            energy = float(np.sum(a.get_positions() ** 2))
            out.append((energy, ra))
        return out

    def relax_neb_bands(self, bands, **kwargs):
        self.neb_calls.append({"n_bands": len(bands), **kwargs})
        outs = []
        for band in bands:
            imgs = []
            energies = []
            for idx, img in enumerate(band):
                e = 0.5 if 0 < idx < len(band) - 1 else 0.0
                c = img.copy()
                c.calc = SinglePointCalculator(c, energy=e)
                set_tags(c, potential_energy=e, raw_score=-e)
                imgs.append(c)
                energies.append(e)
            outs.append(
                NebBandRelaxOutput(
                    images=imgs,
                    energies=energies,
                    converged=True,
                    final_fmax=0.01,
                    steps_taken=3,
                    force_calls=4,
                )
            )
        return outs


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
class TestNativeParallelNEB:
    """GPU MACE tests for ``TorchSimBatchRelaxer.relax_neb_bands``."""

    @pytest.mark.slow
    def test_parallel_neb_basic_run(self, cu3_triangle, cu3_linear, cu3_bent):
        """Multi-band GPU NEB optimizes three distinct Cu3 reaction paths concurrently."""
        relaxer = TorchSimBatchRelaxer(
            device="cuda",
            mace_model_name="mace_matpes_0",
            force_tol=0.1,
            max_steps=100,
            autobatcher=True,
        )

        images1 = interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="idpp")
        images2 = interpolate_path(cu3_triangle, cu3_bent, n_images=3, method="linear")
        images3 = interpolate_path(cu3_linear, cu3_bent, n_images=3, method="idpp")

        results = relaxer.relax_neb_bands(
            [images1, images2, images3],
            fmax=0.5,
            max_steps=50,
            spring_constant=0.1,
            climb=False,
        )

        assert len(results) == 3
        for out in results:
            assert not out.failed
            assert out.steps_taken > 0
            assert out.force_calls > out.steps_taken
            assert out.final_fmax is not None and np.isfinite(out.final_fmax)
            assert len(out.images) == 5
            assert len(out.energies) == 5

    def test_parallel_neb_single_step_and_partial_convergence(
        self, cu3_triangle, cu3_linear, cu3_bent
    ):
        """Grouped bands run independent FIRE trajectories and retire on convergence."""
        relaxer = TorchSimBatchRelaxer(
            device="cuda",
            mace_model_name="mace_matpes_0",
            force_tol=0.1,
            max_steps=100,
        )

        images1 = interpolate_path(cu3_triangle, cu3_linear, n_images=5, method="idpp")
        images2 = interpolate_path(cu3_linear, cu3_bent, n_images=5, method="idpp")

        one_step = relaxer.relax_neb_bands(
            [images1, images2], fmax=1e-6, max_steps=1, spring_constant=0.1
        )
        assert [out.steps_taken for out in one_step] == [1, 1]
        assert all(not out.failed for out in one_step)

        loose = relaxer.relax_neb_bands(
            [images1, images2], fmax=2.0, max_steps=100, spring_constant=0.1
        )
        assert all(out.converged and out.error is None for out in loose)


def test_degenerate_swapped_tet_pair_rejected_before_neb(
    ir4_tetrahedron, ir4_tetrahedron_atom_swapped
):
    """Label-swap of a regular tetrahedron = same minimum: pair must be skipped."""
    from scgo.exceptions import SCGOValidationError

    images = interpolate_path(
        ir4_tetrahedron, ir4_tetrahedron_atom_swapped, n_images=3, method="idpp"
    )
    for img in images[1:-1]:
        assert np.allclose(img.positions, images[0].positions, atol=1e-6)
    with pytest.raises(SCGOValidationError, match="degenerate"):
        validate_initial_neb_path(images)


def test_prepare_neb_endpoints_attaches_slab_fixatoms():
    """Shared prep copies endpoints and attaches FixAtoms from surface_config."""
    from ase import Atoms
    from ase.build import fcc111

    from scgo.surface.config import SurfaceSystemConfig

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max() + 2.0)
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
    assert react is not atoms_a
    assert prod is not atoms_b


def test_run_parallel_neb_search_skips_invalid_pair(tmp_path, cu3_triangle, cu3_linear):
    """Validation failure on one pair skips it without aborting the batch."""
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear)]
    with (
        patch(
            "scgo.ts_search.parallel_neb.prepare_neb_endpoints",
            side_effect=ValueError("bad structure"),
        ),
        patch(
            "scgo.ts_search.parallel_neb._tsh.TorchSimBatchRelaxer",
            return_value=_StubParallelRelaxer(),
        ),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=_gas_neb_cfg(),
            run_dir=tmp_path,
            rng=None,
        )

    assert len(results) == 1
    assert results[0]["status"] == "skipped"
    assert "bad structure" in str(results[0].get("error", ""))


def test_run_parallel_neb_preserves_batch_oom_error(tmp_path, cu3_triangle, cu3_linear):
    """Unrecovered OOM output (failed=True, steps_taken=0) preserves real OOM error."""
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear)]
    relaxer = _StubParallelRelaxer()

    def _oom_neb(bands, **_kw):
        return [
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

    relaxer.relax_neb_bands = _oom_neb  # type: ignore[method-assign]

    with patch(
        "scgo.ts_search.parallel_neb._finalize_neb_result",
        MagicMock(side_effect=AssertionError("finalize must be skipped")),
    ) as finalize_mock:
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=_gas_neb_cfg(),
            run_dir=tmp_path,
            rng=None,
            relaxer=relaxer,
        )

    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert results[0]["neb_converged"] is False
    assert SIMULATED_OOM in str(results[0].get("error", ""))
    finalize_mock.assert_not_called()


def test_parallel_climb_selects_single_vs_two_stage_from_idpp_profile(
    tmp_path, cu3_triangle, cu3_linear
):
    """Endpoint-max IDPP selects two_stage=False; robust interior-max selects two_stage=True."""
    minima = [(0.0, cu3_triangle), (1.0, cu3_linear), (0.0, cu3_linear.copy())]
    relaxer = _StubParallelRelaxer()
    # Band 0: endpoint-max -> single-stage climb; Band 1: interior-max >= 1.0 eV -> two-stage climb.
    profiles = [[0.0, 0.1, 0.2, 0.3, 1.0], [0.0, 0.5, 1.6, 0.4, 0.0]]

    with (
        patch(
            "scgo.ts_search.parallel_neb.evaluate_bands_single_point",
            return_value=profiles,
        ),
        patch("scgo.ts_search.parallel_neb._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.parallel_neb.save_neb_result", MagicMock()),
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

    assert len(results) == 2
    assert len(relaxer.neb_calls) == 1
    assert relaxer.neb_calls[0]["climb"] is True
    assert relaxer.neb_calls[0]["two_stage"] == [False, True]
    assert relaxer.neb_calls[0]["max_steps"] == 20


def test_run_parallel_neb_batches_single_screen_and_forwards_caps(
    tmp_path, cu3_triangle, cu3_linear
):
    """All candidate bands fuse into ONE screen relax_batch and forward concurrency/atom caps."""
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
    relaxer = _StubParallelRelaxer()

    with (
        patch("scgo.ts_search.parallel_neb.validate_initial_neb_path", MagicMock()),
        patch(
            "scgo.ts_search.parallel_neb.validate_initial_neb_energy_profile",
            MagicMock(),
        ),
        patch("scgo.ts_search.parallel_neb._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.parallel_neb.save_neb_result", MagicMock()),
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
    """Energy-screen skips record their own pair indices, not a later pair's."""
    from scgo.exceptions import SCGOValidationError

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
        patch("scgo.ts_search.parallel_neb.validate_initial_neb_path", MagicMock()),
        patch(
            "scgo.ts_search.parallel_neb.validate_initial_neb_energy_profile",
            _profile,
        ),
        patch("scgo.ts_search.parallel_neb._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.parallel_neb.save_neb_result", MagicMock()),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1), (2, 3)],
            minima,
            neb_cfg=_gas_neb_cfg(neb_n_images=3, max_endpoint_mismatch=1.25),
            run_dir=tmp_path,
            rng=None,
            relaxer=_StubParallelRelaxer(),
        )

    skipped = results[0]
    assert skipped["status"] == "skipped"
    assert skipped["pair_id"] == "0_1"
    assert skipped["minima_indices"] == [0, 1]
    assert skipped["reactant_energy"] == 0.0
    assert skipped["product_energy"] == 1.0


def test_run_parallel_neb_reuses_injected_relaxer_and_reports_avg_timings(
    tmp_path, cu3_triangle, cu3_linear
):
    """An injected relaxer is reused without reloading, and per-pair timings use *_avg_s."""
    from scgo.utils.timing_report import sum_neb_seconds_from_ts_results

    minima = [(0.0, cu3_triangle), (1.0, cu3_linear)]
    with (
        patch("scgo.ts_search.parallel_neb.validate_initial_neb_path", MagicMock()),
        patch("scgo.ts_search.parallel_neb._finalize_neb_result", MagicMock()),
        patch("scgo.ts_search.parallel_neb.save_neb_result", MagicMock()),
        patch(
            "scgo.ts_search.parallel_neb._tsh.TorchSimBatchRelaxer",
            MagicMock(),
        ) as relaxer_ctor,
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            minima,
            neb_cfg=_gas_neb_cfg(neb_n_images=3, max_endpoint_mismatch=None),
            run_dir=tmp_path,
            rng=None,
            relaxer=_StubParallelRelaxer(),
        )

    relaxer_ctor.assert_not_called()
    timings = results[0]["timings_s"]
    for key in ("total_wall_avg_s", "neb_optimization_avg_s", "cpu_non_relax_avg_s"):
        assert key in timings and timings[key] >= 0.0
    assert "neb_optimization_s" not in timings
    assert sum_neb_seconds_from_ts_results(results) == pytest.approx(
        timings["neb_optimization_avg_s"]
    )


# ---------------------------------------------------------------------------
# TorchSim native NEB <-> ASE NEB parity (same MACE checkpoint, float64)
# ---------------------------------------------------------------------------

_PARITY_MODEL = "mace_matpes_0"
_PARITY_STEPS = 10


def _parity_relaxer() -> TorchSimBatchRelaxer:
    import torch

    return TorchSimBatchRelaxer(
        device="cuda",
        mace_model_name=_PARITY_MODEL,
        dtype=torch.float64,
        force_tol=0.05,
        max_steps=100,
    )


def _ase_neb_reference(images):
    from ase.mep import NEB as AseNEB
    from ase.optimize import FIRE as AseFIRE

    from scgo.calculators.mace_helpers import MACE

    band = [img.copy() for img in images]
    for img in band:
        img.calc = MACE(model_name=_PARITY_MODEL, default_dtype="float64")
    neb = AseNEB(band, k=0.1, method="improvedtangent")
    fmax0 = neb_max_atom_force(neb.get_forces())
    AseFIRE(neb, logfile=None).run(fmax=1e-6, steps=_PARITY_STEPS)
    positions = np.array([img.get_positions() for img in band])
    energies = [float(img.get_potential_energy()) for img in band]
    return fmax0, positions, energies


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_torchsim_neb_step0_forces_and_multi_band_trajectory_match_ase(
    cu3_triangle, cu3_linear, cu3_bent
):
    """Two distinct Cu3 bands through native GPU relax_neb_bands match serial float64 ASE NEB."""
    images_a = interpolate_path(cu3_triangle, cu3_linear, n_images=5, method="idpp")
    images_b = interpolate_path(cu3_linear, cu3_bent, n_images=5, method="idpp")

    refs = [_ase_neb_reference(images_a), _ase_neb_reference(images_b)]
    relaxer = _parity_relaxer()

    step0 = relaxer.relax_neb_bands(
        [[img.copy() for img in images_a], [img.copy() for img in images_b]],
        fmax=1e-6,
        max_steps=0,
        spring_constant=0.1,
        climb=False,
    )
    outs = relaxer.relax_neb_bands(
        [[img.copy() for img in images_a], [img.copy() for img in images_b]],
        fmax=1e-6,
        max_steps=_PARITY_STEPS,
        spring_constant=0.1,
        climb=False,
    )

    for neb_idx, out in enumerate(outs):
        ref_fmax0, ref_positions, ref_energies = refs[neb_idx]
        assert step0[neb_idx].final_fmax == pytest.approx(ref_fmax0, abs=1e-6, rel=1e-6)
        assert not out.failed
        assert out.steps_taken == _PARITY_STEPS

        positions = np.array([img.get_positions() for img in out.images])
        drift = float(np.abs(positions - ref_positions).max())
        assert drift < 1e-3, f"band {neb_idx} trajectory drifted {drift:.2e} A"

        for img, ref_e in zip(out.images, ref_energies, strict=True):
            e_ts = float(img.get_potential_energy())
            assert abs(e_ts - ref_e) < 1e-4, (
                f"band {neb_idx} energy {e_ts} vs ASE {ref_e}"
            )
