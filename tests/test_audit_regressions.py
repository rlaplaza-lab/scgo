"""Focused regression tests for confirmed bugs fixed in the audit cleanup."""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms

from scgo.exceptions import SCGORuntimeError, SCGOValidationError


def test_save_ts_network_metadata_records_run_id_pointer(tmp_path: Path) -> None:
    """ts_network_metadata.json records current_run_id and run_metadata_relpath."""
    from scgo.ts_search.ts_network import save_ts_network_metadata

    path = save_ts_network_metadata(
        [],
        str(tmp_path),
        ["Pt", "Pt"],
        minima_count=2,
        run_id="run_20260101_000000_000001",
    )
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["current_run_id"] == "run_20260101_000000_000001"
    assert data["run_metadata_relpath"] == "run_20260101_000000_000001/metadata.json"


def test_neb_resume_gate_checks_mic_align_and_perturb_sigma() -> None:
    """NEB checkpoint resume rejects changes to mic, align_endpoints, and perturb_sigma."""
    from scgo.ts_search.neb_checkpoint import _band_definition_matches

    saved = {
        "n_images": 5,
        "spring_constant": 0.1,
        "neb_steps": 50,
        "interpolation_method": "idpp",
        "neb_interpolation_mic": True,
        "align_endpoints": True,
        "perturb_sigma": 0.05,
        "climb": True,
        "neb_tangent_method": "improvedtangent",
        "use_torchsim": False,
    }
    assert _band_definition_matches(
        saved,
        neb_interpolation_mic=True,
        neb_align_endpoints=True,
        neb_perturb_sigma=0.05,
    )
    assert not _band_definition_matches(saved, neb_interpolation_mic=False)
    assert not _band_definition_matches(saved, neb_align_endpoints=False)
    assert not _band_definition_matches(saved, neb_perturb_sigma=0.0)


def test_neb_interpolation_method_case_normalization_and_validation() -> None:
    """Mixed-case 'Idpp'/'Linear' normalize cleanly; unknown methods raise."""
    from scgo.ts_search.neb_interpolation import (
        interpolate_path,
        resolve_neb_band_params,
    )
    from scgo.utils.ts_runner_kwargs import (
        _coerce_neb_field,
        normalize_neb_interpolation_method,
    )

    assert normalize_neb_interpolation_method("Idpp") == "idpp"
    assert normalize_neb_interpolation_method(" LINEAR ") == "linear"
    assert _coerce_neb_field("neb_interpolation_method", "Idpp") == "idpp"

    with pytest.raises(SCGOValidationError, match="neb_interpolation_method"):
        normalize_neb_interpolation_method("ipdd")
    with pytest.raises(SCGOValidationError, match="neb_interpolation_method"):
        _coerce_neb_field("neb_interpolation_method", "ipdd")

    a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    a2 = Atoms("Pt2", positions=[[0, 0, 0], [3.0, 0, 0]], cell=[12, 12, 12])
    with pytest.raises(SCGOValidationError, match="neb_interpolation_method"):
        interpolate_path(a1, a2, n_images=3, method="ipdd")
    for bad_imgs in (0, -2, True):
        with pytest.raises(SCGOValidationError, match="neb_n_images"):
            resolve_neb_band_params(a1, a2, neb_n_images=bad_imgs)


def test_pair_selection_similarity_error_tracked_and_max_pairs_validated(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Similarity-calc errors appear in skip diagnostics; max_pairs <= 0 is rejected."""
    from scgo.param_presets import get_low_effort_ts_search_params
    from scgo.ts_search import transition_state_io as ts_io

    for bad in (0, -1, False):
        with pytest.raises(SCGOValidationError, match="max_pairs"):
            get_low_effort_ts_search_params(system_type="gas_cluster", max_pairs=bad)
        with pytest.raises(SCGOValidationError, match="max_pairs"):
            ts_io.resolve_ts_pair_select_cap(bad)

    a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    a2 = Atoms("Pt2", positions=[[0, 0, 0], [3.2, 0, 0]], cell=[12, 12, 12])

    with pytest.raises(SCGOValidationError, match="max_pairs"):
        ts_io.select_structure_pairs([(0.0, a1), (0.1, a2)], max_pairs=0, use_mic=False)

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("boom similarity")

    monkeypatch.setattr(ts_io, "calculate_structure_similarity", _boom)
    with caplog.at_level(logging.WARNING, logger="scgo.ts_search.transition_state_io"):
        pairs = ts_io.select_structure_pairs([(0.0, a1), (0.1, a2)], use_mic=False)
    assert pairs == []
    assert any("similarity_error=1" in rec.message for rec in caplog.records)


def test_pair_selection_gates_reject_inverted_min_max() -> None:
    """resolve_pair_selection_gates raises SCGOValidationError when min > max."""
    from scgo.pair_selection_defaults import resolve_pair_selection_gates

    with pytest.raises(SCGOValidationError, match="pair_core_rms_min"):
        resolve_pair_selection_gates(
            surface_aware=False,
            adsorbate_aware=True,
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            pair_core_rms_min=2.0,
            pair_core_rms_max=0.5,
        )
    with pytest.raises(SCGOValidationError, match="pair_ads_hop_min"):
        resolve_pair_selection_gates(
            surface_aware=False,
            adsorbate_aware=True,
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            pair_ads_hop_min=3.0,
            pair_ads_hop_max=1.0,
        )


def test_mace_matpes_url_preserves_r2scan_dispersion_and_stress_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MaceUrls.mace_matpes_0 keeps r2SCAN-D3 default and wrap propagates compute_stress."""
    from scgo.calculators import dispersion as disp
    from scgo.calculators.mace_helpers import MaceUrls

    url = MaceUrls.mace_matpes_0
    assert disp.resolve_mace_dispersion_xc(url) == "r2scan"
    assert disp.resolve_mace_dispersion_xc(url, "r2scan") == "r2scan"
    assert (
        disp.resolve_relaxer_dispersion_xc(
            model_kind="mace",
            mace_model_name=url,
            dispersion_xc=disp.DISPERSION_UNSET,
            supplied_model=False,
        )
        == "r2scan"
    )
    kw: dict[str, Any] = {"dispersion_xc": "r2scan"}
    disp.drop_mace_dispersion_unless_matpes(kw, url, explicit=False)
    assert kw["dispersion_xc"] == "r2scan"

    captured_stress: list[bool] = []

    def _fake_make_d3(*, device: Any, dtype: Any, compute_stress: bool = False) -> Any:
        captured_stress.append(bool(compute_stress))
        return SimpleNamespace(
            device=device, dtype=dtype, compute_stress=bool(compute_stress)
        )

    class _FakeSumModel:
        def __init__(self, *models: Any) -> None:
            self.models = models
            self.compute_stress = all(m.compute_stress for m in models)

    monkeypatch.setattr(disp, "make_r2scan_d3_model", _fake_make_d3)
    import torch_sim.models.interface as ts_iface

    monkeypatch.setattr(ts_iface, "SumModel", _FakeSumModel)

    parent_stress = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float64, compute_stress=True
    )
    wrapped = disp.wrap_model_with_r2scan_d3(parent_stress)
    assert captured_stress == [True]
    assert wrapped.compute_stress is True


def test_torchsim_custom_energy_convergence_fn_and_no_stale_energy_attr() -> None:
    """2-arg energy convergence_fn captures flags cleanly without retaining ``_last_custom_convergence_energy``."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    def _energy_conv(state: Any, last_energy: Any) -> torch.Tensor:
        if last_energy is None:
            raise TypeError("last_energy cannot be None")
        return torch.abs(state.energy - last_energy) < 1e-3

    dummy_model = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float64, compute_stress=False
    )
    relaxer = TorchSimBatchRelaxer(
        model=dummy_model,
        device="cpu",
        dtype=torch.float64,
        runner_kwargs={"convergence_fn": _energy_conv},
    )
    assert not hasattr(relaxer, "_last_custom_convergence_energy")

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])

    class _FakeState:
        def __init__(
            self,
            energy: list[float],
            orig_idx: list[int] | None = None,
        ) -> None:
            self.energy = torch.tensor(energy, dtype=torch.float64)
            self.forces = torch.zeros((2 * len(energy), 3), dtype=torch.float64)
            self.system_extras: dict[str, Any] = (
                {"scgo_orig_idx": torch.tensor(orig_idx, dtype=torch.long)}
                if orig_idx is not None
                else {}
            )

        def to_atoms(self) -> list[Atoms]:
            return [atoms.copy() for _ in range(len(self.energy))]

    # Single-system capture without system_extras (fallback path).
    def _fake_optimize(*, system: Any, model: Any, optimizer: Any, **kw: Any) -> Any:
        _ = (system, model, optimizer)
        conv = kw["convergence_fn"]
        st = _FakeState([-1.0])
        conv(st, torch.tensor([-1.0001], dtype=torch.float64))
        return st

    relaxer._ts = SimpleNamespace(optimize=_fake_optimize)
    _state1, captured1, last_e1 = relaxer._run_optimize_with_step_counting(
        [atoms], [atoms], {"convergence_fn": _energy_conv}
    )
    assert not hasattr(relaxer, "_last_custom_convergence_energy")
    flags = relaxer._evaluate_batch_convergence(
        _FakeState([-1.0]),
        [atoms],
        [-1.0],
        [0.0],
        {"convergence_fn": _energy_conv},
        captured_custom_convergence=captured1,
        last_custom_convergence_energy=last_e1,
    )
    assert flags == [True]

    # Multi-system staggered convergence under InFlightAutoBatcher: system 0
    # converges on swap 1 and is popped; swap 2 only evaluates system 1 (unconverged).
    def _fake_autobatched_optimize(
        *, system: Any, model: Any, optimizer: Any, **kw: Any
    ) -> Any:
        _ = (model, optimizer)
        conv = kw["convergence_fn"]
        assert system.system_extras["scgo_orig_idx"].tolist() == [0, 1]
        conv(
            _FakeState([-1.0, -2.0], orig_idx=[0, 1]),
            torch.tensor([-1.0001, -2.5], dtype=torch.float64),
        )
        conv(
            _FakeState([-2.1], orig_idx=[1]),
            torch.tensor([-2.3], dtype=torch.float64),
        )
        return _FakeState([-1.0, -2.1], orig_idx=[0, 1])

    relaxer._ts = SimpleNamespace(optimize=_fake_autobatched_optimize)
    init_state = _FakeState([-1.0, -2.0])
    _state2, captured2, last_e2 = relaxer._run_optimize_with_step_counting(
        [atoms, atoms.copy()], init_state, {"convergence_fn": _energy_conv}
    )
    assert not hasattr(relaxer, "_last_custom_convergence_energy")
    staggered_flags = relaxer._evaluate_batch_convergence(
        _FakeState([-1.0, -2.1], orig_idx=[0, 1]),
        [atoms, atoms.copy()],
        [-1.0, -2.1],
        [0.0, 0.2],
        {"convergence_fn": _energy_conv},
        captured_custom_convergence=captured2,
        last_custom_convergence_energy=last_e2,
    )
    assert staggered_flags == [True, False]


def test_filter_unique_minima_blocks_only_and_empty_active_atom_count() -> None:
    """filter_unique_minima accepts blocks without n_top and active_atom_count does not inflate."""
    from scgo.utils.comparators import (
        ComparatorBlock,
        ComparatorBlocks,
        PureInteratomicDistanceComparator,
    )
    from scgo.utils.helpers import filter_unique_minima

    a1 = Atoms("Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]])
    a2 = Atoms("Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 2.5]])
    blocks = ComparatorBlocks(
        blocks=(
            ComparatorBlock(role="mobile_slab", indices=(0, 1)),
            ComparatorBlock(role="deposit", indices=(2, 3)),
        )
    )
    unique = filter_unique_minima(
        [(0.0, a1), (0.01, a2)],
        energy_tolerance=0.1,
        blocks=blocks,
        component_weights={"mobile_slab": 0.0, "deposit": 1.0},
        cross_weight=1.0,
    )
    assert len(unique) == 2

    # 1-atom zero-weight block must report 0 active atoms (not inflate to n_atoms=20).
    single_block = ComparatorBlocks(
        blocks=(ComparatorBlock(role="deposit", indices=(0,)),)
    )
    cmp_zero = PureInteratomicDistanceComparator(
        n_top=None, blocks=single_block, component_weights={"deposit": 0.0}
    )
    assert cmp_zero.active_atom_count(20) == 0


def test_in_plane_mic_distance_sq_degenerate_1d_and_collinear_cells() -> None:
    """in_plane_mic_distance_sq applies MIC on 1D-periodic strips and collinear 2D cells."""
    from scgo.utils.geometry_math import in_plane_mic_distance_sq

    a = np.array([[0.2, 0.0, 0.0]])
    b = np.array([[9.8, 0.0, 0.0]])
    # pbc=(True, True, False) with zero y-vector -> must downgrade to 1D MIC along x.
    cell_1d = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    d2_1d = in_plane_mic_distance_sq(a, b, cell_1d, (True, True, False))
    assert d2_1d[0, 0] == pytest.approx(0.4**2, abs=1e-9)

    # Collinear non-zero 2D vectors -> ASE MIC fallback instead of raw Euclidean 9.6^2.
    cell_collinear = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    d2_col = in_plane_mic_distance_sq(a, b, cell_collinear, (True, True, False))
    assert d2_col[0, 0] == pytest.approx(0.4**2, abs=1e-9)


def test_resolve_auto_params_validates_fmax() -> None:
    """fmax='auto' and fmax <= 0 raise SCGOValidationError in resolve_auto_params."""
    from scgo.utils.run_helpers import resolve_auto_params

    for bad_fmax in ("auto", -1.0, 0.0, True):
        with pytest.raises(SCGOValidationError, match="fmax"):
            resolve_auto_params(
                chosen_go="ga",
                algo_params={"fmax": bad_fmax},
                composition=["Pt", "Pt"],
                system_type="gas_cluster",
            )


def test_setup_database_rejects_glob_chars_and_ro_probe_stays_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setup_database rejects *?[] filenames; RO stoichiometry probe decodes numbers RO."""
    from scgo.database import discovery as disc
    from scgo.database.helpers import setup_database
    from scgo.utils.validation import validate_safe_path_segment

    # Wildcard pattern remains valid by default for discover_db_files.
    assert validate_safe_path_segment("*.db", "db_filename") == "*.db"

    tmpl = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    for bad_name in ("ga_[1].db", "ga_*.db", "ga_?.db"):
        with pytest.raises(SCGOValidationError, match="db_filename"):
            setup_database(
                output_dir=str(tmp_path),
                db_filename=bad_name,
                atoms_template=tmpl,
            )

    # Create a real DB, delete its `species` table entries, and verify _probe_db_stoichiometry_ro
    # still resolves stoichiometry purely via read-only SQLite (never opening RW).
    from scgo.database.connection import close_data_connection

    da = setup_database(
        output_dir=str(tmp_path), db_filename="ro_probe.db", atoms_template=tmpl
    )
    pt2 = tmpl.copy()
    da.add_unrelaxed_candidate(pt2, description="init:seed")
    pt2.info["key_value_pairs"] = {"raw_score": -1.0}
    da.add_relaxed_step(pt2)
    close_data_connection(da, log_errors=False)

    db_path = tmp_path / "ro_probe.db"
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("DELETE FROM species")
        conn.commit()

    counts = disc._probe_db_stoichiometry_ro(db_path)
    assert counts == {"Pt": 2}


def test_create_initial_cluster_batch_validates_mode_with_plan_and_preserves_scope() -> (
    None
):
    """Invalid mode rejected even when plan is supplied; emit_init_diagnostics preserves ContextVar."""
    from scgo.initialization.initializers import (
        _ACTIVE_INIT_DIAGNOSTICS,
        batch_init_diagnostics_scope,
        create_initial_cluster_batch,
        emit_init_diagnostics,
        plan_batch_initialization,
    )

    rng = np.random.default_rng(7)
    plan = plan_batch_initialization(["Pt", "Pt"], 1, rng, mode="random_spherical")
    with pytest.raises(SCGOValidationError, match='Unsupported mode: "bogus_mode"'):
        create_initial_cluster_batch(["Pt", "Pt"], 1, rng, mode="bogus_mode", plan=plan)

    with batch_init_diagnostics_scope():
        before_collector = _ACTIVE_INIT_DIAGNOSTICS.get()
        assert before_collector is not None
        emit_init_diagnostics(1, verbosity=0)
        assert _ACTIVE_INIT_DIAGNOSTICS.get() is before_collector


def test_projection_tilted_cell_extent_and_single_atom_no_spin() -> None:
    """lift_positions_clear_of_slab uses |c_z| on tilted cells; n_mobile=1 breaks cleanly."""
    from scgo.ase_ga_patches.mutations._projection import (
        lift_positions_clear_of_slab,
        project_steric_and_connectivity,
    )

    # Tilted c-vector: norm=20.0, but Cartesian z-extent |c_z|=10.0.
    slab = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 8.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [17.3205, 0.0, 10.0]],
        pbc=(True, True, False),
    )
    # Lifting from z=8.5 by >= 2.0 would exceed |c_z|=10.0 (though < ||c||=20.0).
    pos = np.array([[0.0, 0.0, 8.5]])
    lifted = lift_positions_clear_of_slab(
        pos, np.array([78]), slab, {(78, 78): 2.5}, surface_normal_axis=2
    )
    assert lifted[0, 2] == pytest.approx(8.5)

    # n_mobile=1 with check_connectivity=True should finish cleanly with no clash.
    single = project_steric_and_connectivity(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([78]),
        {(78, 78): 2.0},
        check_connectivity=True,
    )
    assert np.allclose(single, [[0.0, 0.0, 0.0]])


def test_placement_site_height_window_ignores_unreachable_pythagorean_floor() -> None:
    """Unreachable coordinator's 0.35*d_min floor must not discard a valid bridge/hollow site."""
    from scgo.cluster_adsorbate.placement import _pythagorean_site_height_bounds
    from scgo.cluster_adsorbate.sites import SurfaceSiteCandidate

    # Atom 0 at r_perp=1.00 (d_min=0.5, d_max=1.10 -> ceil=sqrt(1.1^2-1.0^2)≈0.458).
    # Atom 1 at r_perp=1.40 (still in coordinating shell; d_min=1.35, d_max=1.38 ->
    # unreachable since r_perp > d_max, zero steric clash since r_perp > d_min, yet
    # artificial 0.35*1.35=0.4725 > 0.458 would previously discard this valid site).
    site_pos = np.array([[-1.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    cand = SurfaceSiteCandidate(
        site_type="edge",
        anchor=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_index=0,
    )
    win = _pythagorean_site_height_bounds(
        cand,
        site_pos,
        raw_pair_bounds=[(0.5, 1.10), (1.35, 1.38)],
        sidx=0,
        cfg_min=None,
        cfg_max=None,
    )
    assert win is not None
    assert win[0] <= win[1]


def test_deposition_caps_ca_max_placement_attempts_and_warns_on_elevated_clamp(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Surface config max_placement_attempts caps at CA default (80) to avoid retry explosion."""
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.deposition import (
        _bounded_outer_trials,
        _resolve_deposition_ca_and_cf,
    )

    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0], [2.7, 2.7, 0]],
        cell=[5.4, 5.4, 15.0],
        pbc=(True, True, False),
    )
    cfg = SurfaceSystemConfig(slab=slab, max_placement_attempts=350)
    ca, _cf = _resolve_deposition_ca_and_cf(cfg, None)
    assert ca.max_placement_attempts == ClusterAdsorbateConfig().max_placement_attempts

    cfg_small = SurfaceSystemConfig(slab=slab, max_placement_attempts=25)
    ca_small, _ = _resolve_deposition_ca_and_cf(cfg_small, None)
    assert ca_small.max_placement_attempts == 25

    with caplog.at_level(logging.WARNING, logger="scgo.surface.deposition"):
        eff = _bounded_outer_trials(350, 32, "test-clamp")
    assert eff == 32
    assert any("Clamped test-clamp" in rec.message for rec in caplog.records)


def test_minima_validation_raises_on_mixed_reject_and_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mixed clean rejection + calculator exception with 0 confirmed raises SCGORuntimeError."""
    from ase.calculators.emt import EMT

    from scgo.minima_search import core as core_mod

    a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    a2 = Atoms("Pt2", positions=[[0, 0, 0], [2.7, 0, 0]], cell=[12, 12, 12])
    calls = {"n": 0}

    def _fake_validate(*_a: Any, **_k: Any) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        raise RuntimeError("calculator exploded")

    monkeypatch.setattr(core_mod, "_validate_one_candidate", _fake_validate)
    with pytest.raises(SCGORuntimeError, match="exception"):
        core_mod._validate_candidates_with_hessian(
            [(0.0, a1), (0.1, a2)],
            calculator=EMT(),
            fmax_threshold=0.05,
            check_hessian=True,
            imag_freq_threshold=10.0,
            output_dir=str(tmp_path),
            validation_n_jobs=1,
            verbosity=0,
        )


def test_atomic_write_xyz_wraps_serialization_error_as_scgo_file_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-OSError failures from ase_write are wrapped as SCGOFileError (parity with JSON)."""
    from scgo.exceptions import SCGOFileError
    from scgo.utils import atomic_json as aj_mod

    def _boom(*_a: Any, **_k: Any) -> None:
        raise ValueError("bad xyz payload")

    monkeypatch.setattr(aj_mod, "ase_write", _boom)
    with pytest.raises(SCGOFileError, match="Failed to serialize XYZ"):
        aj_mod.atomic_write_xyz(str(tmp_path / "out.xyz"), Atoms("H"))


def test_package_top_level_exports_and_runner_run_id_signature() -> None:
    """Top-level scgo exports composition helpers/selector; run_go_ts accepts run_id."""
    import inspect

    import scgo
    from scgo.database.sync import RetryConfig, database_retry

    for name in (
        "build_one_element_compositions",
        "build_two_element_compositions",
        "select_scgo_minima_algorithm",
    ):
        assert hasattr(scgo, name)
        assert name in scgo.__all__

    assert "run_id" in inspect.signature(scgo.run_go_ts).parameters
    assert "run_id" in inspect.signature(scgo.run_go_ts_campaign).parameters

    # Unknown or non-str log_level in database_retry raises SCGOValidationError.
    for bad_level in (None, "bogus_level"):
        with pytest.raises(SCGOValidationError, match="log_level"):
            database_retry(
                lambda: 42,
                config=RetryConfig(max_retries=1),
                log_level=bad_level,  # type: ignore[arg-type]
            )


def test_basinhopping_resume_reads_adsorbate_tags_from_bootstrapped_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BH ads_movable derives from the bootstrapped a_current frame tags, not caller atoms."""
    from ase.calculators.emt import EMT

    from scgo.algorithms import basinhopping_go as bh_mod

    bootstrapped = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 2.97]],
        cell=[12, 12, 12],
        pbc=False,
    )
    bootstrapped.set_tags([0, 0, 1, 1])

    # Caller frame has different/untagged tags (all zeros).
    caller_frame = bootstrapped.copy()
    caller_frame.set_tags([0, 0, 0, 0])
    caller_frame.calc = EMT()

    orig_bootstrap = bh_mod.bootstrap_unrelaxed_seed_candidate

    def _bootstrap_with_tags(da: Any, _atoms: Any, **kwargs: Any) -> Atoms:
        cand = orig_bootstrap(da, bootstrapped, **kwargs)
        cand.set_tags([0, 0, 1, 1])
        return cand

    captured_ads_movable: list[list[int]] = []
    orig_bh_state = bh_mod._BHState

    def _spy_bh_state(*args: Any, **kwargs: Any) -> Any:
        st = orig_bh_state(*args, **kwargs)
        captured_ads_movable.append(list(st.ads_movable))
        return st

    monkeypatch.setattr(
        bh_mod, "bootstrap_unrelaxed_seed_candidate", _bootstrap_with_tags
    )
    monkeypatch.setattr(bh_mod, "_BHState", _spy_bh_state)
    bh_mod.bh_go(
        caller_frame,
        output_dir=str(tmp_path),
        rng=np.random.default_rng(7),
        niter=1,
        niter_local_relaxation=1,
        clean=True,
        verbosity=0,
    )
    assert captured_ads_movable == [[2, 3]]


def test_run_go_rejects_invalid_cluster_adsorbate_config(tmp_path: Path) -> None:
    """Invalid ``cluster_adsorbate_config`` raises SCGOValidationError (not AttributeError)."""
    from scgo.runner_api import run_go

    with pytest.raises(SCGOValidationError, match="ClusterAdsorbateConfig"):
        run_go(
            ["Pt", "Pt"],
            params={"calculator": "EMT", "cluster_adsorbate_config": "bad"},
            system_type="gas_cluster",
            output_dir=tmp_path,
            verbosity=0,
        )
