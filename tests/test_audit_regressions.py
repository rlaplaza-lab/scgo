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

    from scgo.utils.comparators import PureInteratomicDistanceComparator

    monkeypatch.setattr(PureInteratomicDistanceComparator, "get_differences", _boom)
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
    torch = pytest.importorskip("torch")
    ts_iface = pytest.importorskip("torch_sim.models.interface")

    monkeypatch.setattr(ts_iface, "SumModel", _FakeSumModel)

    parent_stress = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float64, compute_stress=True
    )
    wrapped = disp.wrap_model_with_r2scan_d3(parent_stress)
    assert captured_stress == [True]
    assert wrapped.compute_stress is True


def test_torchsim_custom_energy_convergence_fn_and_no_stale_energy_attr() -> None:
    """2-arg energy convergence_fn captures flags cleanly without retaining ``_last_custom_convergence_energy``."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    def _energy_conv(state: Any, last_energy: Any) -> Any:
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

    # 1-atom zero-weight block is rejected by validate_block_weights_have_active_pairs.
    single_block = ComparatorBlocks(
        blocks=(ComparatorBlock(role="deposit", indices=(0,)),)
    )
    with pytest.raises(SCGOValidationError, match="weight > 0"):
        PureInteratomicDistanceComparator(
            n_top=None, blocks=single_block, component_weights={"deposit": 0.0}
        )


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


def test_ensure_torchsim_version_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from scgo.exceptions import SCGOConfigurationError
    from scgo.utils import mlip_extras as me

    monkeypatch.setattr(me, "package_version_at_least", lambda _d, _m: False)
    monkeypatch.setattr(me.importlib.metadata, "version", lambda _d: "0.6.1")
    fake_real = SimpleNamespace(
        __file__="/fake/torch_sim/__init__.py", __version__="0.6.1"
    )
    monkeypatch.setitem(me.sys.modules, "torch_sim", fake_real)
    with pytest.raises(SCGOConfigurationError, match="0.7.0"):
        me.ensure_torchsim_version("0.7.0")
    monkeypatch.setattr(me, "package_version_at_least", lambda _d, _m: True)
    me.ensure_torchsim_version("0.7.0")


def test_evict_batcher_cached_states_and_torchsim_constraints() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_autobatch import evict_batcher_cached_states
    from scgo.calculators.torchsim_constraints import (
        TorchSimFixBondLengths,
        build_torchsim_point_group_from_ase_batch,
    )

    in_flight = SimpleNamespace(
        _batched="buf", _first_batch="first", states_iterator="it", _pending=["a"]
    )
    binning = SimpleNamespace(batched_states=[["s0"]])
    evict_batcher_cached_states(in_flight, binning, None, False)
    assert in_flight._batched is None and in_flight._pending == []
    assert binning.batched_states == []

    with pytest.raises(SCGOValidationError, match="bond_lengths"):
        TorchSimFixBondLengths(torch.tensor([[0, 1]]), torch.tensor(1.5))
    with pytest.raises(SCGOValidationError, match="bond_lengths"):
        TorchSimFixBondLengths(torch.tensor([[0, 1]]), torch.tensor([[1.5, 2.0]]))

    # Slightly perturbed regular tetrahedron (Td) so symmetry snapping changes positions.
    td = Atoms(
        "Pt4",
        positions=[
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.02],
        ],
    )
    orig = td.get_positions().copy()
    assert build_torchsim_point_group_from_ase_batch([td], "Td", tol=0.5) is not None
    assert np.allclose(td.get_positions(), orig)
    td_snap = td.copy()
    assert (
        build_torchsim_point_group_from_ase_batch(
            [td_snap], "Td", tol=0.5, snap_in_place=True
        )
        is not None
    )
    assert not np.allclose(td_snap.get_positions(), orig)


def test_geometry_math_tilted_degenerate_and_template_boost() -> None:
    from scgo.initialization.initialization_config import (
        TEMPLATE_DIVERSITY_BOOST_FACTOR,
    )
    from scgo.initialization.strategy_allocation import _calculate_template_weight
    from scgo.utils import geometry_math as gm

    rare = _calculate_template_weight("octahedron", 1, {"octahedron": 1, "cube": 9}, 10)
    common = _calculate_template_weight(
        "octahedron", 1, {"octahedron": 9, "cube": 1}, 10
    )
    assert rare - common == pytest.approx(TEMPLATE_DIVERSITY_BOOST_FACTOR * 0.8)
    assert {"kabsch_proper_and_improper", "WRAP_EPS", "wrap_fractional_coords"} <= set(
        gm.__all__
    )

    theta = np.deg2rad(30.0)
    rot_y = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    cell0 = np.diag([10.0, 10.0, 20.0])
    pos0 = np.array([[1.0, 2.0, 5.0], [3.0, 2.0, 5.0]])
    d_sq = gm.in_plane_mic_distance_sq(
        pos0 @ rot_y.T, pos0 @ rot_y.T, cell=cell0 @ rot_y.T, pbc=[True, True, False]
    )
    assert d_sq[0, 1] == pytest.approx(4.0, abs=1e-9)

    collinear = np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    _, d2 = gm.find_mic_fast(
        np.array([[6.0, 0.0, 0.0]]), collinear, [True, True, False]
    )
    assert d2[0] == pytest.approx(1.0)
    coplanar = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 5.0, 0.0]])
    _, d3 = gm.find_mic_fast(np.array([[6.0, 6.0, 0.0]]), coplanar, [True, True, True])
    assert d3[0] == pytest.approx(np.sqrt(2.0))
    tilted = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [4.0, 3.0, 10.0]])
    _, df = gm.find_mic_fast(np.array([[4.5, 0.0, 5.0]]), tilted, [True, True, False])
    assert df[0] == pytest.approx(np.hypot(0.5, 5.0))


def test_mirror_centering_array_preservation_and_frozen_core_restore() -> None:
    from ase.constraints import FixAtoms

    from scgo.algorithms.search_context import _restore_frozen_core_frame
    from scgo.ase_ga_patches.mutations.breathing import BreathingMutation
    from scgo.ase_ga_patches.mutations.mirror import MirrorMutation
    from scgo.initialization.atomic_radii import build_blmin_from_zs

    parent = Atoms(
        "Pt3OH",
        positions=[
            [1.0, 1.0, 1.0],
            [3.6, 1.0, 1.0],
            [2.3, 3.2, 1.0],
            [2.3, 1.8, 3.0],
            [2.3, 1.8, 3.96],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[0, 0, 0, 1, 1],
    )
    magmoms = np.array([1.1, 1.2, 1.3, 0.4, 0.1])
    charges = np.array([0.2, -0.1, 0.0, -0.5, 0.4])
    parent.set_initial_magnetic_moments(magmoms)
    parent.set_initial_charges(charges)
    blmin = build_blmin_from_zs([1, 8, 78], ratio=0.5)

    child = MirrorMutation(
        blmin,
        n_top=5,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[0],
        rng=np.random.default_rng(0),
    ).mutate(parent)
    assert child is not None
    bbox_mid = 0.5 * (child.positions.min(axis=0) + child.positions.max(axis=0))
    assert np.allclose(bbox_mid, [8.0, 8.0, 8.0], atol=1e-9)
    assert np.allclose(child.get_initial_magnetic_moments(), magmoms)
    assert np.allclose(child.get_initial_charges(), charges)

    bchild = BreathingMutation(
        blmin, n_top=5, system_type="gas_cluster", rng=np.random.default_rng(1)
    ).mutate(parent)
    assert bchild is not None
    assert np.allclose(bchild.get_initial_magnetic_moments(), magmoms)

    ref = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms = Atoms("Pt2H", positions=[[5.0, 5.0, 5.0], [7.5, 5.0, 5.0], [6.2, 5.0, 7.0]])
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    _restore_frozen_core_frame(
        atoms, n_slab=0, reference_core_positions=ref, surface_mode=False
    )
    assert np.allclose(atoms.positions[:2], ref)
    assert np.allclose(atoms.positions[2], [1.2, 0.0, 2.0])


def test_neb_resume_calculator_identity_and_misc_utils_and_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import os

    from ase.build import fcc111
    from ase.calculators.emt import EMT
    from ase.constraints import FixBondLengths

    import scgo
    from scgo.algorithms.basinhopping_go import bh_go
    from scgo.ase_ga_patches._slab_clash import SlabClashChecker
    from scgo.ase_ga_patches.mutations.rattle import RattleMutation
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.cluster_adsorbate.relax import relax_metal_cluster_with_adsorbate
    from scgo.database.helpers import extract_minima_from_database_file
    from scgo.initialization.atomic_radii import build_blmin_from_zs
    from scgo.param_presets import get_default_params
    from scgo.runner_params import _run_campaign_loop, format_completion_details
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.deposition import _build_slab_deposition_context
    from scgo.surface.presets import make_n_doped_graphite_surface_config
    from scgo.ts_search.neb_checkpoint import resume_completed_pair, save_neb_result
    from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter
    from scgo.utils.helpers import finite_float_or_none
    from scgo.utils.parallel_workers import resolve_n_jobs_to_workers
    from scgo.utils.run_helpers import log_configuration, prepare_algorithm_kwargs
    from scgo.utils.ts_runner_kwargs import (
        NebRunConfig,
        calculator_identity_from_params,
        resolve_ts_neb_knobs,
    )

    # NEB resume rejects calculator identity mismatch.
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10])
    minima = [(-1.0, h2.copy()), (-1.0, h2.copy())]
    id_a = calculator_identity_from_params("MACE", {"model_name": "small"})
    id_b = calculator_identity_from_params("MACE", {"model_name": "large"})
    knobs = resolve_ts_neb_knobs(
        "gas_cluster", {"neb_n_images": 5, "neb_spring_constant": 0.1, "neb_steps": 50}
    )
    cfg_a = NebRunConfig.from_resolved_knobs(
        knobs, require_first_order_saddle=False, calculator_identity=id_a
    )
    cfg_b = NebRunConfig.from_resolved_knobs(
        knobs, require_first_order_saddle=False, calculator_identity=id_b
    )
    res: dict[str, Any] = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "system_type": "gas_cluster",
        "n_images": 5,
        "spring_constant": 0.1,
        "fmax": cfg_a.neb_fmax,
        "neb_steps": 50,
        "interpolation_method": cfg_a.neb_interpolation_method,
        "climb": cfg_a.neb_climb,
        "align_endpoints": cfg_a.neb_align_endpoints,
        "perturb_sigma": cfg_a.neb_perturb_sigma,
        "neb_interpolation_mic": cfg_a.neb_interpolation_mic,
        "neb_tangent_method": cfg_a.neb_tangent_method,
        "ts_target_mode": cfg_a.ts_target_mode,
        "freeze_core_geometry": False,
        "calculator_identity": id_a,
        "reactant_energy": -1.0,
        "product_energy": -1.0,
        "ts_energy": -0.5,
        "barrier_height": 0.5,
        "ts_image_index": 2,
        "use_torchsim": False,
        "reactant_structure": h2.copy(),
        "product_structure": h2.copy(),
        "transition_state": h2.copy(),
        "minima_indices": [0, 1],
        "minima_provenance": [{"energy": -1.0}, {"energy": -1.0}],
    }
    neb_dir = tmp_path / "neb_id"
    save_neb_result(res, str(neb_dir), "0_1")
    assert (
        resume_completed_pair(neb_dir, "0_1", minima, 0, 1, neb_cfg=cfg_a) is not None
    )
    assert resume_completed_pair(neb_dir, "0_1", minima, 0, 1, neb_cfg=cfg_b) is None

    # finite_float_or_none, knob name, small-float log, simple niter.
    assert finite_float_or_none("bad") is None and finite_float_or_none(True) is None
    assert finite_float_or_none("1.5") == pytest.approx(1.5)
    with pytest.raises(SCGOValidationError, match="validation_n_jobs"):
        resolve_n_jobs_to_workers(0, name="validation_n_jobs")

    params: dict[str, Any] = dict(get_default_params())
    with caplog.at_level(logging.INFO, logger="scgo.utils.run_helpers"):
        log_configuration(
            params, "bh", "Pt2", 2, {"temperature": 1e-9, "fmax": 1e-7}, verbosity=1
        )
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "1e-09" in joined and "1e-07" in joined and "0.000000" not in joined
    kw = prepare_algorithm_kwargs(
        {"niter": 1, "fmax": 0.05},
        params,
        chosen_go="simple",
        system_type="gas_cluster",
        composition=["Pt", "Pt"],
    )
    assert "niter" not in kw

    # Cluster-adsorbate relax None validation status + auto rigid fragment.
    core = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    oh = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]])
    pre = Atoms("OH", positions=[[1.25, 0, 2.0], [1.25, 0, 2.97]])
    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh,
        config=ClusterAdsorbateConfig(validate_combined_structure=False),
        freeze_fragment_internal_geometry=True,
        steps=2,
        preplaced=pre,
    )
    assert info["structure_ok_initial"] is None and info["structure_ok_final"] is None
    assert any(isinstance(c, FixBondLengths) for c in relaxed.constraints)

    # High-coverage N-doped graphite + per-side vacuum warning.
    cfg_nd = make_n_doped_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=2, n_dopants=4, seed=0
    )
    ctx_nd = _build_slab_deposition_context(cfg_nd.slab, axis=2, config=cfg_nd)
    assert np.max(ctx_nd.defect_weights) > np.min(ctx_nd.defect_weights)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scgo.surface.config"):
        SurfaceSystemConfig(
            slab=fcc111("Pt", size=(2, 2, 2), vacuum=4.0, orthogonal=True)
        )
    assert any("per-side vacuum" in r.getMessage() for r in caplog.records)

    # Campaign fail_fast + failed= log + SCGO_SKIP_PYTORCH_CONFIG.
    failed: list[str] = []
    out: dict[str, list[int]] = _run_campaign_loop(
        ["ok", "boom"],
        key_fn=lambda _i, x: x,
        step_fn=lambda _i, x, _k: (
            (_ for _ in ()).throw(ValueError("bad")) if x == "boom" else [1]
        ),
        empty_factory=list,
        campaign_name="test_campaign",
        verbosity=1,
        campaign_logger=logging.getLogger("test_campaign"),
        failed_keys=failed,
    )
    assert out == {"ok": [1], "boom": []} and failed == ["boom"]
    assert "failed=1" in format_completion_details(compositions=2, failed=1)
    with pytest.raises(ValueError, match="bad"):
        _run_campaign_loop(
            ["boom"],
            key_fn=lambda _i, x: x,
            step_fn=lambda _i, _x, _k: (_ for _ in ()).throw(ValueError("bad")),
            empty_factory=list,
            campaign_name="test_campaign",
            verbosity=1,
            campaign_logger=logging.getLogger("test_campaign"),
            fail_fast=True,
        )
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("SCGO_SKIP_PYTORCH_CONFIG", "1")
    scgo.configure()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    monkeypatch.delenv("SCGO_SKIP_PYTORCH_CONFIG")
    scgo.configure()
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"

    # DB expression index default True + warning on untagged relaxed DB.
    pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    pt2.calc = EMT()
    bh_dir = tmp_path / "bh_idx"
    bh_go(
        pt2,
        output_dir=str(bh_dir),
        niter=1,
        niter_local_relaxation=2,
        verbosity=0,
        rng=np.random.default_rng(0),
    )
    with contextlib.closing(sqlite3.connect(str(bh_dir / "bh_go.db"))) as conn:
        idx_names = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
    assert "idx_systems_final_unique_json" in idx_names
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scgo.database.helpers"):
        assert (
            extract_minima_from_database_file(
                bh_dir / "bh_go.db", run_id="r1", require_final=True
            )
            == []
        )
    assert any(
        "none tagged final_unique_minimum=True" in r.getMessage()
        for r in caplog.records
    )

    # Strongly sheared 2D cell clash checker + surface_normal_axis=0 GA mutation.
    cell = np.array([[5.0, 0.0, 0.0], [15.0, 4.0, 0.0], [0.0, 0.0, 20.0]])
    slab = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=cell, pbc=[True, True, False])
    blmin = build_blmin_from_zs([78], ratio=0.7)
    assert SlabClashChecker(
        slab.get_atomic_numbers(),
        slab.get_positions(),
        np.asarray(slab.cell, dtype=float),
        np.asarray(slab.pbc, dtype=bool),
        blmin,
    ).is_too_close(np.array([78]), np.array([[0.5, 4.0, 5.0]]))
    both = slab + Atoms(
        "Pt", positions=[[0.5, 4.0, 5.0]], cell=cell, pbc=[True, True, False]
    )
    assert fails_fast_geometric_prefilter(both, blmin, n_slab=1, use_mic=True)

    slab_z = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    perm = [2, 0, 1]
    slab_x = slab_z.copy()
    slab_x.set_cell(np.asarray(slab_z.cell)[np.ix_(perm, perm)], scale_atoms=False)
    slab_x.set_positions(slab_z.positions[:, perm])
    slab_x.set_pbc((False, True, True))
    x_top = float(np.max(slab_x.positions[:, 0]))
    y_c, z_c = np.mean(slab_x.positions[:, 1:], axis=0)
    mob = Atoms(
        "Pt2",
        positions=[[x_top + 2.3, y_c, z_c], [x_top + 2.3, y_c + 2.6, z_c]],
        cell=slab_x.cell,
        pbc=slab_x.pbc,
    )
    mut = RattleMutation(
        blmin,
        n_top=2,
        system_type="surface_cluster",
        surface_normal_axis=0,
        rng=np.random.default_rng(0),
    ).mutate(slab_x + mob)
    assert mut is not None
    assert np.allclose(mut.positions[: len(slab_x)], slab_x.positions)
    assert float(np.min(mut.positions[len(slab_x) :, 0])) > x_top


def test_cutandsplice_preserves_parent_slab_per_atom_arrays() -> None:
    """CutAndSplicePairing preserves slab and mobile initial_magmoms from parent_full."""
    from ase import Atoms
    from ase.build import fcc111

    from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
    from scgo.initialization.atomic_radii import build_blmin_from_zs

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    z_top = float(np.max(slab.positions[:, 2]))
    cx, cy = np.mean(slab.positions[:, :2], axis=0)
    mob1 = Atoms(
        "Pt4",
        positions=[
            [cx - 1.3, cy - 1.3, z_top + 2.4],
            [cx + 1.3, cy - 1.3, z_top + 2.4],
            [cx - 1.3, cy + 1.3, z_top + 2.4],
            [cx + 1.3, cy + 1.3, z_top + 2.4],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    mob2 = Atoms(
        "Pt4",
        positions=[
            [cx - 1.3, cy, z_top + 2.4],
            [cx + 1.3, cy, z_top + 2.4],
            [cx, cy - 1.3, z_top + 4.4],
            [cx, cy + 1.3, z_top + 4.4],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    p1 = slab + mob1
    p2 = slab + mob2
    slab_mag = np.full(len(slab), 1.25)
    mob_mag = np.full(len(mob1), 0.5)
    expected_mag = np.concatenate([slab_mag, mob_mag])
    p1.set_initial_magnetic_moments(expected_mag)
    p2.set_initial_magnetic_moments(expected_mag)

    pairing = CutAndSplicePairing(
        slab=slab,
        n_top=len(mob1),
        blmin=build_blmin_from_zs([78], ratio=0.7),
        system_type="surface_cluster",
        rng=np.random.default_rng(7),
    )
    child = pairing.cross(p1, p2)
    assert child is not None
    assert np.allclose(child.get_initial_magnetic_moments(), expected_mag)


def test_pre_v1_audit_regressions_surface_init_ga_and_runners(tmp_path: Path) -> None:
    """Fast regressions for stepped terraces, dopant remap, fragment bounds, breathing drag, templates, and runner preflight."""
    from ase.build import fcc111
    from ase.calculators.emt import EMT

    from scgo.ase_ga_patches.mutations.breathing import BreathingMutation
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.cluster_adsorbate.relax import relax_metal_cluster_with_adsorbate
    from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
    from scgo.initialization.atomic_radii import build_blmin_from_zs
    from scgo.initialization.templates import (
        generate_template_matches,
        grow_template_via_facets,
    )
    from scgo.runner_api import run_go_campaign
    from scgo.surface.layers import slab_exposed_top_layer_indices
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.surface.presets import make_n_doped_graphite_surface_config
    from scgo.system_types import AdsorbateDefinition

    # 1. Partial upper terrace triggers unoccluded-atom exposure on stepped slab.
    slab_full = fcc111("Pt", size=(4, 4, 3), vacuum=8.0, orthogonal=True)
    z_max = float(slab_full.positions[:, 2].max())
    x_mid = float(np.median(slab_full.positions[:, 0]))
    remove = [
        i
        for i, pos in enumerate(slab_full.positions)
        if pos[2] > z_max - 0.3 and pos[0] < x_mid
    ]
    terrace = slab_full.copy()
    del terrace[remove]
    exposed = slab_exposed_top_layer_indices(terrace, axis=2)
    assert len(exposed) > int(
        np.sum(terrace.positions[:, 2] > terrace.positions[:, 2].max() - 0.3)
    )

    # 2. Slab reorder remaps slab.info["dopant_atom_indices"].
    nd_cfg = make_n_doped_graphite_surface_config(
        slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
    )
    reordered_cfg, _ = prepare_slab_search_surface_config(nd_cfg)
    dop_idxs = reordered_cfg.slab.info.get("dopant_atom_indices")
    assert dop_idxs is not None
    syms = reordered_cfg.slab.get_chemical_symbols()
    assert all(syms[int(i)] == "N" for i in dop_idxs)

    # 3. _FragmentMutation validates adsorption_height_min/max up front.
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    with pytest.raises(SCGOValidationError, match="height_max"):
        FragmentRepositionMutation(
            blmin=build_blmin_from_zs([1, 8, 78], ratio=0.6),
            n_top=5,
            system_type="surface_cluster_adsorbate",
            adsorbate_definition=ads_def,
            adsorption_height_min=3.0,
            adsorption_height_max=2.0,
            rng=np.random.default_rng(0),
        )

    # 4. BreathingMutation drags attached positive-tag adsorbates on core-subset breathing.
    pt3oh = Atoms(
        "Pt3OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
            [1.3, 0.75, 3.07],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[0, 0, 0, 1, 1],
    )
    bm = BreathingMutation(
        build_blmin_from_zs([1, 8, 78], ratio=0.6),
        n_top=5,
        system_type="gas_cluster_adsorbate",
        target_tags=[0],
        rng=np.random.default_rng(2),
    )
    bchild = bm.mutate(pt3oh)
    assert bchild is not None
    assert bchild.get_distance(3, 4) == pytest.approx(0.97, abs=1e-6)
    assert not np.allclose(bchild.positions[3], pt3oh.positions[3])

    # 5. Template <4-atom growth forwards min_distance_factor; include_near=False checks exact sizes.
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    grown = grow_template_via_facets(
        pt2,
        ["Pt", "Pt", "Pt"],
        1.0,
        16.0,
        np.random.default_rng(0),
        min_distance_factor=0.7,
    )
    assert grown is not None and len(grown) == 3
    exact_6 = generate_template_matches(
        ["Pt"] * 6,
        6,
        rng=np.random.default_rng(0),
        include_exact=True,
        include_near=False,
    )
    poly_types = {
        str(a.info.get("template_type"))
        for a in exact_6
        if not str(a.info.get("template_type", "")).startswith("symmetry:")
    }
    assert poly_types == {"octahedron"}

    # 6. run_go_campaign rejects invalid go_target_mode up front before trials.
    with pytest.raises(SCGOValidationError, match="go_target_mode"):
        run_go_campaign(
            [["Pt", "Pt"]],
            params={"go_target_mode": "adsorbate_repositioning"},
            system_type="gas_cluster",
            output_dir=str(tmp_path / "bad_target"),
            verbosity=0,
        )

    # 7. 2D slab in relax_metal_cluster_with_adsorbate handles periodic slab cleanly.
    slab2d = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    relaxed_slab, _ = relax_metal_cluster_with_adsorbate(
        slab2d,
        EMT(),
        oh,
        config=ClusterAdsorbateConfig(validate_combined_structure=False),
        steps=1,
        rng=np.random.default_rng(0),
    )
    assert len(relaxed_slab) == len(slab2d) + 2


def test_pre_v1_audit_regressions_ts_neb_and_torchsim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast regressions for neb_surface_cell_remap=False, polish force_tol, TorchSim tangent & finalize."""
    from ase.build import fcc111

    from scgo.ts_search.neb_alignment import (
        align_and_polish_frozen_core_pair,
        align_product_for_neb,
    )
    from scgo.ts_search.parallel_neb import run_parallel_neb_search
    from scgo.ts_search.transition_state import find_transition_state
    from scgo.utils.ts_runner_kwargs import NebRunConfig, resolve_ts_neb_knobs

    # 1. surface_cell_remap=False prevents lattice-vector remapping of bonded moieties; True enables it.
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    n_s = len(slab)
    z0 = float(slab.positions[:, 2].max()) + 2.0
    a = slab.copy() + Atoms("Pt2", positions=[[0.5, 0.5, z0], [3.0, 0.5, z0]])
    cell_shift = np.asarray(slab.cell[0], dtype=float)
    b = slab.copy() + Atoms(
        "Pt2",
        positions=[
            [0.5 + cell_shift[0], 0.5 + cell_shift[1], z0],
            [3.0 + cell_shift[0], 0.5 + cell_shift[1], z0],
        ],
    )
    pos_remap, _ = align_product_for_neb(
        a,
        b.get_positions(),
        n_slab=n_s,
        surface_cell_remap=True,
        allow_symmetry_copies=False,
    )
    pos_no_remap, _ = align_product_for_neb(
        a,
        b.get_positions(),
        n_slab=n_s,
        surface_cell_remap=False,
        allow_symmetry_copies=False,
    )
    assert np.allclose(pos_remap[n_s:], a.positions[n_s:], atol=1e-6)
    assert np.allclose(pos_no_remap[n_s:], b.positions[n_s:], atol=1e-6)

    # 2. TorchSim NEB rejects non-default neb_tangent_method.
    h2a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], cell=[10, 10, 10])
    h2b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], cell=[10, 10, 10])
    knobs = resolve_ts_neb_knobs("gas_cluster", {"neb_tangent_method": "aseneb"})
    cfg = NebRunConfig.from_resolved_knobs(knobs, require_first_order_saddle=False)
    with pytest.raises(SCGOValidationError, match="neb_tangent_method"):
        run_parallel_neb_search(
            [(0, 1)],
            [(0.0, h2a), (0.0, h2b)],
            neb_cfg=cfg,
            run_dir=tmp_path / "pneb_bad_tangent",
            rng=None,
            relaxer=SimpleNamespace(),
            verbosity=0,
        )
    with pytest.raises(SCGOValidationError, match="neb_tangent_method"):
        find_transition_state(
            h2a,
            h2b,
            calculator=None,
            output_dir=str(tmp_path / "ts_bad_tangent"),
            pair_id="0_1",
            use_torchsim=True,
            neb_tangent_method="aseneb",
            relaxer=SimpleNamespace(),
            verbosity=0,
        )

    # 3. align_and_polish_frozen_core_pair temporarily syncs relaxer.force_tol.
    seen_tols: list[float] = []

    class _TolSpyRelaxer:
        force_tol = 0.05
        preserve_frame = False

        def relax_batch(
            self, batch: list[Atoms], **_kw: Any
        ) -> list[tuple[float, Atoms]]:
            seen_tols.append(self.force_tol)
            return [(-1.0, img.copy()) for img in batch]

    spy = _TolSpyRelaxer()
    r_core = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 0, 2.0], [1.2, 0, 2.97]],
        cell=[12, 12, 12],
    )
    p_core = r_core.copy()
    p_core.positions[0, 0] += 0.05
    p_core.positions[2:, 0] += 0.3
    stub_cfg: Any = SimpleNamespace(
        freeze_core_geometry=True,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        n_slab=0,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        neb_fmax=0.4,
    )
    align_and_polish_frozen_core_pair(r_core, p_core, stub_cfg, relaxer=spy)
    assert seen_tols and seen_tols[0] == pytest.approx(0.4)
    assert spy.force_tol == pytest.approx(0.05)

    # 4. TorchSim finalize_atoms clears stale forces when forces=None; build_torchsim_relaxer does not pin max_atoms_to_try.
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.calculators import torchsim_helpers as tsh
    from scgo.calculators.torchsim_params import _finalize_torchsim_atoms

    stale = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    stale.arrays["forces"] = np.ones((2, 3))
    stale.calc = SinglePointCalculator(stale, energy=-2.0, forces=np.ones((2, 3)))
    finalized = _finalize_torchsim_atoms(stale, stale.copy(), -1.5, forces=None)
    assert "forces" not in finalized.arrays
    assert finalized.calc is not None and "forces" not in finalized.calc.results
    assert finalized.get_potential_energy() == pytest.approx(-1.5)

    from scgo.utils import torchsim_policy as tsp

    dummy_m = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float64, compute_stress=False
    )
    captured_init: dict[str, Any] = {}
    monkeypatch.setattr(tsp, "is_mace_like_calculator", lambda _c: True)
    monkeypatch.setattr(tsp, "is_uma_like_calculator", lambda _c: False)
    monkeypatch.setattr(tsp, "is_upet_like_calculator", lambda _c: False)
    monkeypatch.setattr(
        "scgo.calculators.mace_helpers.try_extract_torchsim_model_from_mace_calculator",
        lambda _c: dummy_m,
    )
    monkeypatch.setattr(
        tsh, "TorchSimBatchRelaxer", lambda **kw: captured_init.update(kw) or kw
    )
    tsh.build_torchsim_relaxer(
        SimpleNamespace(model_name="mace_mp_small", dispersion_xc=None),
        fmax=0.05,
        max_steps=10,
        expected_max_atoms=12,
        torchsim_params={"autobatcher": True},
    )
    assert "max_atoms_to_try" not in captured_init.get("autobatcher_kwargs", {})
    assert captured_init.get("expected_max_atoms") == 12
    monkeypatch.undo()
    from scgo.symmetry.constraints import PointGroupProjection

    monkeypatch.setattr(
        "scgo.utils.mlip_extras.ensure_torchsim_version", lambda *_a, **_k: None
    )
    rel_pg = tsh.TorchSimBatchRelaxer(
        model=dummy_m, device="cpu", target_point_group="   "
    )
    td_atoms = Atoms(
        "Pt4",
        positions=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
    )
    td_atoms.set_constraint(PointGroupProjection(td_atoms, "Td"))
    with pytest.raises(SCGOValidationError, match="PointGroupProjection"):
        rel_pg._prepare_batch_atoms([td_atoms])
