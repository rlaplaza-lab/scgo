"""Transition-state search integration tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase_ga.data import DataConnection

from scgo.database.connection import close_data_connection
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.database.helpers import extract_minima_from_database_file, setup_database
from scgo.database.registry import get_registry
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import ensure_final_id, set_tags
from scgo.metadata.persist import mark_final_minima_in_db
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.system_types import AdsorbateDefinition, StructureValidationPolicy
from scgo.ts_search.transition_state_io import (
    load_minima_by_composition,
    save_transition_state_results,
    select_structure_pairs,
)
from scgo.ts_search.transition_state_run import (
    run_transition_state_search,
)
from scgo.utils.helpers import filter_unique_minima
from tests.helpers import (
    assert_db_final_row,
    create_cu2_ts_searches_dir,
    create_preparedb,
    mark_test_minima_as_final,
    write_minima_db,
)
from tests.ts_search.neb_fixtures import StubNebRelaxer, make_ts_result_stub, pt_slab


@pytest.fixture
def mock_database_dir(tmp_path: Path) -> str:
    return str(create_cu2_ts_searches_dir(tmp_path / "cu2_db", n_minima=3))


def test_load_minima_by_composition(mock_database_dir: str) -> None:
    searches_dir = Path(mock_database_dir) / "Cu2_searches"
    minima = load_minima_by_composition(str(searches_dir), composition=["Cu", "Cu"])

    assert "Cu2" in minima
    assert len(minima["Cu2"]) == 3

    # Check minima are sorted by energy
    energies = [e for e, _ in minima["Cu2"]]
    assert energies == sorted(energies)


def test_save_transition_state_results(tmp_path: Path) -> None:
    ts_results: list[dict[str, Any]] = [
        {
            "status": "success",
            "pair_id": "0_1",
            "minima_indices": [0, 1],
            "minima_provenance": [
                {"run_id": "run_a", "systems_row_id": 7, "source_db": "ga_go.db"},
                {"run_id": "run_a", "systems_row_id": 9, "source_db": "ga_go.db"},
            ],
            "neb_converged": True,
            "n_images": 5,
            "spring_constant": 0.1,
            "reactant_energy": -1.0,
            "product_energy": -0.9,
            "ts_energy": -0.5,
            "barrier_height": 0.5,
            "error": None,
            "ts_image_index": 3,
        },
        {
            "status": "failed",
            "pair_id": "1_2",
            "neb_converged": False,
            "n_images": 5,
            "spring_constant": 0.1,
            "reactant_energy": -1.0,
            "product_energy": -0.8,
            "ts_energy": None,
            "barrier_height": None,
            "error": "Test error",
        },
    ]

    save_transition_state_results(ts_results, str(tmp_path), composition=["Cu", "Cu"])

    summary_path = tmp_path / "results_summary.json"
    assert summary_path.exists()

    with open(summary_path) as f:
        summary = json.load(f)

    assert summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert "scgo_version" in summary and summary["scgo_version"] != "unknown"
    assert "created_at" in summary
    assert summary["formula"] == "Cu2"
    assert summary["num_total_pairs"] == 2
    assert summary["num_successful"] == 1
    assert summary["num_converged"] == 1
    assert len(summary["results"]) == 2


def test_save_transition_state_results_skipped_pair(tmp_path: Path) -> None:
    ts_results = [
        {
            "status": "skipped",
            "pair_id": "0_1",
            "error": "validation failed",
        },
    ]
    save_transition_state_results(ts_results, str(tmp_path), composition=["Cu", "Cu"])
    summary_path = tmp_path / "results_summary.json"
    assert summary_path.exists()
    with open(summary_path) as f:
        summary = json.load(f)
    assert summary["num_total_pairs"] == 1
    assert summary["num_successful"] == 0
    assert summary["num_converged"] == 0
    assert summary["results"][0]["status"] == "skipped"
    assert summary["results"][0]["error"] == "validation failed"


def test_run_transition_state_search_parallel_neb_requires_torchsim(
    mock_database_dir: str,
) -> None:
    params = {"calculator": "EMT"}

    with pytest.raises(
        SCGOValidationError, match="use_parallel_neb requires use_torchsim=True"
    ):
        run_transition_state_search(
            composition=["Cu", "Cu"],
            system_type="gas_cluster",
            output_dir=mock_database_dir,
            params=params,
            verbosity=0,
            max_pairs=1,
            neb_n_images=3,
            neb_fmax=0.3,
            neb_steps=10,
            use_torchsim=False,
            use_parallel_neb=True,
        )


def test_max_bands_still_uses_parallel_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``use_parallel_neb=True`` always dispatches to the parallel runner.

    Surface presets pass ``parallel_neb_max_bands=4`` so the runner chunks
    bands four-at-a-time; that must not fall back to the serial path.
    """
    from ase import Atoms

    from scgo.ts_search import transition_state_run as ts_run_mod
    from scgo.utils.helpers import get_cluster_formula

    atoms_a = Atoms("Cu2", positions=[[0, 0, 0], [2.2, 0, 0]], cell=[12, 12, 12])
    atoms_b = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0.3, 0]], cell=[12, 12, 12])
    formula = get_cluster_formula(["Cu", "Cu"])
    serial_calls: list[dict[str, Any]] = []
    parallel_calls: list[dict[str, Any]] = []

    def _fake_serial(*_a: Any, **kwargs: Any) -> list[Any]:
        serial_calls.append(kwargs)
        return []

    def _fake_parallel(*_a: Any, **kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
        parallel_calls.append(kwargs)
        return [], {}

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", StubNebRelaxer
    )

    monkeypatch.setattr(
        ts_run_mod,
        "load_minima_by_composition",
        lambda *_a, **_k: {formula: [(0.0, atoms_a), (0.1, atoms_b)]},
    )
    monkeypatch.setattr(
        ts_run_mod, "select_structure_pairs", lambda *_a, **_k: [(0, 1)]
    )
    monkeypatch.setattr(ts_run_mod, "get_calculator_class", lambda _n: object)
    monkeypatch.setattr(ts_run_mod, "_run_serial_neb_search", _fake_serial)
    monkeypatch.setattr(ts_run_mod, "run_parallel_neb_search", _fake_parallel)
    monkeypatch.setattr(
        ts_run_mod, "resolve_ts_torchsim_flags", lambda *_a, **_k: (True, True)
    )

    for max_bands, out in ((1, tmp_path / "a"), (2, tmp_path / "b")):
        serial_calls.clear()
        parallel_calls.clear()
        ts_run_mod.run_transition_state_search(
            composition=["Cu", "Cu"],
            system_type="gas_cluster",
            output_dir=str(out),
            params={"calculator": "EMT", "calculator_kwargs": {}},
            verbosity=0,
            use_torchsim=True,
            use_parallel_neb=True,
            parallel_neb_max_bands=max_bands,
            neb_steps=2,
            dedupe_minima=False,
        )
        assert serial_calls == []
        assert len(parallel_calls) == 1
        assert parallel_calls[0].get("parallel_neb_max_bands") == max_bands


def test_run_transition_state_search_parallel_neb_executes_and_forwards_rng(
    monkeypatch: pytest.MonkeyPatch, mock_database_dir: str
) -> None:
    """Parallel NEB executes via ``relax_neb_bands`` and forwards ``rng`` and ``neb_perturb_sigma``."""
    created_relaxers: list[StubNebRelaxer] = []

    def _emt_sp(atoms: Atoms) -> float:
        work = atoms.copy()
        work.calc = EMT()
        return float(work.get_potential_energy())

    def _make_stub(*_a: Any, **_kw: Any) -> StubNebRelaxer:
        rel = StubNebRelaxer(
            sp_energy=_emt_sp,
            endpoint_energy=-3.4,
            interior_energy=-2.8,
        )
        created_relaxers.append(rel)
        return rel

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _make_stub
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_calculator_class", lambda _n: object
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.resolve_ts_torchsim_flags",
        lambda *_a, **_k: (True, True),
    )

    import scgo.ts_search.transition_state as ts_mod

    real_interp = ts_mod.interpolate_path
    captured: list[dict[str, Any]] = []

    def wrapper(
        a1: Atoms, a2: Atoms, n_images: int, method: str, **kwargs: Any
    ) -> list[Atoms]:
        captured.append(kwargs)
        return real_interp(a1, a2, n_images=n_images, method=method, **kwargs)

    monkeypatch.setattr("scgo.ts_search.parallel_neb.interpolate_path", wrapper)

    neb_pert = 0.05
    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=mock_database_dir,
        params={"calculator": "MACE", "calculator_kwargs": {}},
        verbosity=0,
        max_pairs=2,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={"max_steps": 5},
        neb_perturb_sigma=neb_pert,
        min_saddle_prominence=None,
        require_first_order_saddle=False,
        seed=2025,
    )

    assert isinstance(results, list)
    assert len(results) > 0
    for r in results:
        assert r["status"] in {"success", "skipped"}
        assert r["use_torchsim"] is True
        assert r["use_parallel_neb"] is True
        assert isinstance(r["pair_id"], str) and r["pair_id"]
        assert isinstance(r["neb_converged"], bool)
    assert any(r["status"] == "success" and r["neb_converged"] is True for r in results)
    assert created_relaxers and any(rel.neb_calls for rel in created_relaxers)

    assert captured, "interpolate_path was not called in parallel NEB path"
    for kw in captured:
        assert "rng" in kw and isinstance(kw["rng"], np.random.Generator)
        assert kw.get("perturb_sigma") == pytest.approx(neb_pert)


def test_run_transition_state_search_no_minima(tmp_path: Path) -> None:
    params = {"calculator": "EMT"}

    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params=params,
        verbosity=0,
    )

    assert results == []


def test_run_transition_state_search_deduplicates_minima(tmp_path: Path) -> None:
    """Deduplicate identical minima across run directories."""
    # Build two run_* dirs with identical Cu2 minima
    for run_id in ("run_A", "run_B"):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        db_path = run_dir / "candidates.db"

        db = create_preparedb(Atoms("Cu2"), db_path, population_size=10)

        # Two distinct geometries (will be duplicated across run dirs)
        atoms1 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms1.center(vacuum=5.0)
        atoms1.calc = EMT()
        set_tags(atoms1, raw_score=-10.0)
        db.add_unrelaxed_candidate(atoms1, description="Cu2_a")

        atoms2 = Atoms("Cu2", positions=[[0, 0, 0], [1.2, 2.2, 0]])
        atoms2.center(vacuum=5.0)
        atoms2.calc = EMT()
        set_tags(atoms2, raw_score=-10.0)
        db.add_unrelaxed_candidate(atoms2, description="Cu2_b")

        # Mark relaxed (use DataConnection so add_relaxed_step sets relaxed=1 correctly)
        da = DataConnection(str(db_path))
        while da.get_number_of_unrelaxed_candidates() > 0:
            a = da.get_an_unrelaxed_candidate()
            a.calc = EMT()
            set_tags(a, raw_score=-a.get_potential_energy())
            da.add_relaxed_step(a)

        mark_test_minima_as_final(db_path)

    # Load raw minima (contains duplicates across the two run dirs)
    minima_by_formula = load_minima_by_composition(
        str(tmp_path), composition=["Cu", "Cu"]
    )
    assert "Cu2" in minima_by_formula
    raw_minima = minima_by_formula["Cu2"]

    # Raw minima should contain 4 entries (2 per run)
    assert len(raw_minima) == 4

    # Deduplicate using the same helper used in run_minima.py / TS code (gas: n_top = n_cluster)
    deduped = filter_unique_minima(raw_minima, 0.1, n_top=2, mic=False)

    # Energy tolerances may cause 1 or 2 unique minima depending on calculator
    # behavior — assert only that deduplication reduces the number of minima.
    assert len(deduped) < len(raw_minima)

    # Pair counts should not increase after deduplication (usually decrease)
    raw_pairs = select_structure_pairs(raw_minima, use_mic=False)
    dedup_pairs = select_structure_pairs(deduped, use_mic=False)
    assert len(dedup_pairs) <= len(raw_pairs)


def test_find_transition_state_reports_final_fmax_and_neb_converged(
    tmp_path: Path, cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    from scgo.ts_search.transition_state import find_transition_state

    atoms1 = cu3_triangle.copy()
    atoms2 = cu3_linear.copy()

    # Attach EMT calculators so energies/forces are available
    calc = EMT()
    atoms1.calc = calc
    atoms2.calc = calc

    outdir = str(tmp_path)

    # Use extremely tight fmax and very small neb_steps to force NOT converged
    res = find_transition_state(
        atoms1,
        atoms2,
        calculator=calc,
        output_dir=outdir,
        pair_id="0_1",
        n_images=3,
        neb_steps=1,
        fmax=1e-6,
        verbosity=0,
    )

    assert res["status"] == "failed"
    assert isinstance(res["final_fmax"], float)
    assert np.isfinite(res["final_fmax"])
    assert res["final_fmax"] > 1e-6
    assert res["steps_taken"] == 1
    assert res["neb_converged"] is False


def _pt2_entries(
    geometries: list[list[list[float]]],
) -> list[tuple[Atoms, float, dict[str, Any]]]:
    entries: list[tuple[Atoms, float, dict[str, Any]]] = []
    for idx, pos in enumerate(geometries, start=1):
        atoms = Atoms("Pt2", positions=pos)
        atoms.center(vacuum=5.0)
        atoms.calc = EMT()
        energy = float(atoms.get_potential_energy())
        atoms.calc = None
        entries.append((atoms, energy, {"gaid": idx}))
    return entries


def _stub_pt2_find_ts(
    react: Atoms,
    prod: Atoms,
    _calc: Any,
    *,
    output_dir: Any,
    pair_id: str,
    **_kwargs: Any,
) -> dict[str, Any]:
    _ = output_dir
    ts_atoms = react.copy()
    pos = ts_atoms.get_positions()
    pos[1] = 0.5 * (pos[1] + prod.get_positions()[1]) + [0.0, 0.2, 0.0]
    ts_atoms.set_positions(pos)
    ts_atoms.calc = None
    return make_ts_result_stub(pair_id, atoms=ts_atoms)


def test_run_transition_state_search_tags_non_ga_db_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tag converged TSs back into minima DBs named 'bh_go.db' or 'simple_go.db'."""
    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        _stub_pt2_find_ts,
    )
    geoms = [
        [[0.0, 0.0, 0.0], [2.25, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [2.95, 0.0, 0.0]],
    ]
    for db_name in ("bh_go.db", "simple_go.db"):
        sub_root = tmp_path / db_name.replace(".db", "")
        db_file = str(
            write_minima_db(
                sub_root / "Pt2_searches" / "run_20260101_120000" / db_name,
                _pt2_entries(geoms),
            )
        )
        results = run_transition_state_search(
            composition=["Pt", "Pt"],
            system_type="gas_cluster",
            output_dir=str(sub_root),
            params={"calculator": "EMT"},
            seed=1,
            verbosity=0,
            max_pairs=1,
            neb_n_images=3,
            neb_steps=50,
            energy_gap_threshold=10.0,
            similarity_tolerance=1e-4,
            minima_energy_tolerance=0.01,
            tag_ts_in_db=True,
        )
        assert len(results) == 1
        assert results[0]["status"] == "success"
        with get_connection(db_file) as da:
            ts_rows = [
                r
                for r in da.get_all_relaxed_candidates()
                if get_tag(r, "is_transition_state") and get_tag(r, "final_unique_ts")
            ]
        assert len(ts_rows) == 1, f"Expected 1 tagged TS row in {db_name}"
        assert get_tag(ts_rows[0], "ts_pair_id") == "0_1"


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_run_transition_state_search_torchsim(tmp_path: Path) -> None:
    """Test TS search with TorchSim batched forces finds a converged interior saddle on GPU."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    composition = ["Cu", "Ag", "Au", "Au"]
    isomer_a = Atoms(
        "CuAgAu2",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.2, 0.0], [1.3, -2.2, 0.0]],
    )
    isomer_a.center(vacuum=6.0)
    isomer_b = Atoms(
        "CuAgAu2",
        positions=[[0.0, 0.0, 0.0], [1.3, 2.2, 0.0], [2.6, 0.0, 0.0], [1.3, -2.2, 0.0]],
    )
    isomer_b.center(vacuum=6.0)

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        mace_model_name="mace_matpes_0",
        force_tol=0.02,
        max_steps=100,
    )
    (e_a, rel_a), (e_b, rel_b) = relaxer.relax_batch([isomer_a, isomer_b], steps=100)

    run_dir = tmp_path / "AgAu2Cu_searches" / "run_20260101_120000"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "candidates.db"
    db = create_preparedb(Atoms("CuAgAu2"), db_path, population_size=10)
    energies_by_confid: dict[int, float] = {}
    for idx, (energy, struct) in enumerate([(e_a, rel_a), (e_b, rel_b)], start=1):
        cand = struct.copy()
        cand.calc = None
        db.add_unrelaxed_candidate(cand, description=f"isomer_{idx}")
        energies_by_confid[int(cand.info["confid"])] = float(energy)
    da = DataConnection(str(db_path))
    while da.get_number_of_unrelaxed_candidates() > 0:
        a = da.get_an_unrelaxed_candidate()
        set_tags(a, raw_score=-energies_by_confid[int(a.info["confid"])])
        da.add_relaxed_step(a)
    mark_test_minima_as_final(db_path)

    torchsim_params = {
        "device": "cuda",
        "mace_model_name": "mace_matpes_0",
        "force_tol": 0.1,
    }

    results = run_transition_state_search(
        composition=composition,
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "MACE", "calculator_kwargs": {}},
        verbosity=0,
        max_pairs=1,
        dedupe_minima=False,
        neb_n_images=5,
        neb_fmax=0.2,
        neb_steps=100,
        neb_climb=True,
        use_torchsim=True,
        use_parallel_neb=False,
        torchsim_params=torchsim_params,
    )

    assert len(results) == 1
    for result in results:
        assert result.get("use_torchsim") is True
        assert result["status"] == "success"
        assert result["neb_converged"] is True
        assert result.get("force_calls", 0) > 0


def test_run_transition_state_search_auto_tags_mixed_db_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: ``tag_ts_in_db=True`` discovers mixed DB formats and tags a TS."""
    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag

    run_dir = tmp_path / "Pt2_searches" / "run_20260102_120000"
    bh_db = str(
        write_minima_db(
            run_dir / "bh_go.db",
            _pt2_entries([[[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]]]),
        )
    )
    simple_db = str(
        write_minima_db(
            run_dir / "simple_go.db",
            _pt2_entries([[[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]]]),
        )
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        _stub_pt2_find_ts,
    )

    results = run_transition_state_search(
        composition=["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT"},
        seed=1,
        verbosity=0,
        max_pairs=2,
        neb_n_images=3,
        neb_steps=50,
        energy_gap_threshold=10.0,
        similarity_tolerance=1e-4,
        minima_energy_tolerance=0.01,
        tag_ts_in_db=True,
    )

    assert len(results) >= 1
    assert all(r["status"] == "success" for r in results)

    def _count_ts_markers(dbfile: str) -> int:
        with get_connection(dbfile) as da:
            rows = da.get_all_relaxed_candidates()
        return sum(
            1
            for r in rows
            if get_tag(r, "is_transition_state") and get_tag(r, "final_unique_ts")
        )

    assert (_count_ts_markers(bh_db) + _count_ts_markers(simple_db)) == 1


def test_surface_ts_geometry_gate_uses_fixed_prefix_for_slab_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post-run deposit/connectivity gate validates ``surface_adsorbate`` in two stages.

    For ``surface_adsorbate`` the slab is reordered so fixed layers are ``0..n_fixed-1``
    and the top layers (+ adsorbate) stay mobile. With ``n_slab_deposit=n_fixed``, the
    gate must first validate the mobile top slab layer ``atoms[:total]`` against
    ``n_fixed``, and then validate the adsorbate suffix against the full slab
    ``total``. Without ``n_slab_deposit`` it only runs the single ``total`` stage.
    """
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.ts_search.transition_state_run import _apply_surface_ts_geometry_gate

    slab, _n_s, _z_top = pt_slab(size=(2, 2, 2), vacuum=6.0)
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    n_fixed = int(part.n_fixed)
    total = len(cfg.slab)
    assert n_fixed < total  # mobile top layers exist for this system type

    adsorbate_definition = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O"],
    )
    adsorbate = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    combined = cfg.slab.copy() + adsorbate
    combined.set_tags([0] * total + [1])

    captured: list[tuple[int, int]] = []

    def _fake_deposit(
        atoms: Atoms, n_slab: int, *, surface_normal_axis: int, **kw: Any
    ) -> tuple[bool, str]:
        _ = surface_normal_axis, kw
        captured.append((len(atoms), int(n_slab)))
        return True, ""

    monkeypatch.setattr(
        "scgo.surface.validation.validate_supported_cluster_deposit", _fake_deposit
    )
    monkeypatch.setattr(
        "scgo.surface.validation.validate_surface_config_slab_prefix",
        lambda *a, **k: None,
    )

    ts_result: list[dict[str, Any]] = [
        {
            "status": "success",
            "reactant_structure": combined,
            "product_structure": combined,
            "transition_state": combined,
        }
    ]

    # With n_slab_deposit=n_fixed, each of (reactant, product, TS) runs both stages:
    # (1) mobile slab [:total] against n_fixed, (2) full system against total.
    _apply_surface_ts_geometry_gate(
        ts_result,
        surface_config=cfg,
        system_type="surface_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(n_slab_deposit=n_fixed),
    )
    assert captured == [(total, n_fixed), (len(combined), total)] * 3
    assert ts_result[0]["status"] == "success"

    # Even with n_slab_deposit=None, a mobile-top-layer slab still runs both stages.
    captured.clear()
    ts_result = [
        {
            "status": "success",
            "reactant_structure": combined,
            "product_structure": combined,
            "transition_state": combined,
        }
    ]
    _apply_surface_ts_geometry_gate(
        ts_result,
        surface_config=cfg,
        system_type="surface_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(n_slab_deposit=None),
    )
    assert captured == [(total, n_fixed), (len(combined), total)] * 3

    # On a fully fixed slab (fix_all_slab_atoms=True), the gate runs only the
    # total-slab adsorbate stage.
    captured.clear()
    cfg_fixed = SurfaceSystemConfig(slab=cfg.slab, fix_all_slab_atoms=True)
    ts_result = [
        {
            "status": "success",
            "reactant_structure": combined,
            "product_structure": combined,
            "transition_state": combined,
        }
    ]
    _apply_surface_ts_geometry_gate(
        ts_result,
        surface_config=cfg_fixed,
        system_type="surface_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(n_slab_deposit=None),
    )
    assert captured == [(len(combined), total)] * 3


def _add_relaxed_pt2_row(da: Any, positions: Any, energy: float, desc: str) -> Atoms:
    a = Atoms("Pt2", positions=positions)
    a.center(vacuum=5.0)
    a.info.setdefault("key_value_pairs", {})["raw_score"] = -energy
    a.info.setdefault("data", {})
    da.add_unrelaxed_candidate(a, description=desc)
    da.add_relaxed_step(a)
    return a


def _setup_pt2_run_db(
    formula_dir: Path, run_id: str, rows: list[tuple[Any, float]]
) -> Path:
    run_dir = formula_dir / run_id
    run_dir.mkdir(parents=True)
    template = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    da = setup_database(
        run_dir, "ga_go.db", template, initial_candidate=template, run_id=run_id
    )
    for idx, (pos, e) in enumerate(rows):
        _add_relaxed_pt2_row(da, pos, e, f"ga:{run_id}_{idx}")
    close_data_connection(da)
    return run_dir / "ga_go.db"


def test_ts_search_uses_only_tagged_final_minima(tmp_path: Path) -> None:
    """TS search loads only ``final_unique_minimum`` rows and ignores untagged rows."""
    formula_dir = tmp_path / "Pt2_searches"
    db_path = _setup_pt2_run_db(
        formula_dir,
        "run_test",
        [
            ([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]], 0.0),
            ([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], 0.2),
            ([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], 0.5),
        ],
    )
    from contextlib import closing

    with closing(sqlite3.connect(str(db_path))) as conn:
        cur = conn.cursor()
        relaxed_rows = [
            (rid, json.loads(kvp_s) if kvp_s else {})
            for rid, kvp_s in cur.execute(
                "SELECT id, key_value_pairs FROM systems ORDER BY id"
            )
            if (json.loads(kvp_s) if kvp_s else {}).get("relaxed") == 1
        ]
        assert len(relaxed_rows) == 3
        for (row_id, kvp), cid in zip(relaxed_rows, ("c1", "c2", "c3"), strict=True):
            kvp.update({"confid": cid, "final_id": cid})
            cur.execute(
                "UPDATE systems SET key_value_pairs = ? WHERE id = ?",
                (json.dumps(kvp), row_id),
            )
        conn.commit()

    extracted = extract_minima_from_database_file(
        db_path, "run_test", require_final=False
    )
    final_info = [
        {
            "atoms": Atoms(
                "Pt2",
                positions=extracted[idx][1].positions,
                info={"key_value_pairs": {"run_id": "run_test", "confid": cid}},
            ),
            "energy": e,
            "rank": idx + 1,
            "final_written": f"f{idx + 1}",
            "final_id": cid,
        }
        for idx, (cid, e) in enumerate((("c1", 0.0), ("c2", 0.2)))
    ]
    mark_final_minima_in_db(final_info, base_dir=str(formula_dir))

    loaded = load_minima_by_composition(str(formula_dir), ["Pt", "Pt"])
    assert [round(e, 6) for e, _ in loaded["Pt2"]] == [0.0, 0.2]

    results = run_transition_state_search(
        ["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        verbosity=0,
        max_pairs=None,
        neb_steps=5,
    )
    assert len(results) == 1 and results[0]["pair_id"] == "0_1"
    assert_db_final_row(str(db_path), None, expect_final_id=False)
    from contextlib import closing

    with closing(sqlite3.connect(str(db_path))) as conn:
        tagged = sum(
            1
            for (kvp_json,) in conn.execute("SELECT key_value_pairs FROM systems")
            if (json.loads(kvp_json) if kvp_json else {}).get("final_unique_minimum")
        )
    assert tagged == 2


def test_load_minima_by_composition_returns_all_tagged_finals(tmp_path: Path) -> None:
    """TS loader sees every tagged final even when earlier untagged run DBs exist."""
    formula_dir = tmp_path / "Pt2_searches"
    composition = ["Pt", "Pt"]
    _setup_pt2_run_db(formula_dir, "run_prior_a", [([[0, 0, 0], [2.5, 0, 0]], 1.0)])
    _setup_pt2_run_db(formula_dir, "run_prior_b", [([[0, 0, 0], [2.55, 0, 0]], 1.1)])
    assert (
        len(list_discovered_db_paths_with_run(formula_dir, composition=composition))
        == 2
    )

    db_path = _setup_pt2_run_db(
        formula_dir,
        "run_loader",
        [
            ([[0, 0, 0], [2.5, 0, 0]], 0.0),
            ([[0, 0, 0], [2.7, 0, 0]], 0.15),
            ([[0, 0, 0], [2.9, 0, 0]], 0.3),
        ],
    )
    get_registry(formula_dir).register_database(
        db_path, composition=composition, run_id="run_loader"
    )
    db_minima = extract_minima_from_database_file(
        db_path, "run_loader", require_final=False
    )
    final_info = []
    for rank, (energy, atoms) in enumerate(db_minima, start=1):
        atoms.info.get("key_value_pairs", {}).pop("run_id", None)
        final_info.append(
            {
                "atoms": atoms,
                "energy": energy,
                "rank": rank,
                "final_written": f"minimum_{rank:02d}.xyz",
                "final_id": ensure_final_id(atoms, energy),
            }
        )
    summary = mark_final_minima_in_db(
        final_info, base_dir=str(formula_dir), db_paths=[str(db_path)]
    )
    assert summary["rows_updated"] == 3
    loaded = load_minima_by_composition(
        str(formula_dir), composition, prefer_final_unique=True
    )
    assert list(loaded.keys()) == ["Pt2"] and len(loaded["Pt2"]) == 3


def test_run_transition_state_search_dedupe_false_with_tag_db_skips_final_unique_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``dedupe_ts=False`` must not create ``final_unique_ts/`` even when ``tag_ts_in_db=True``."""
    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state", _stub_pt2_find_ts
    )
    db_file = str(
        write_minima_db(
            tmp_path / "Pt2_searches" / "run_20260101_120000" / "ga_go.db",
            _pt2_entries(
                [
                    [[0.0, 0.0, 0.0], [2.25, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [2.95, 0.0, 0.0]],
                ]
            ),
        )
    )
    results = run_transition_state_search(
        composition=["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT"},
        seed=1,
        verbosity=0,
        max_pairs=1,
        neb_n_images=3,
        neb_steps=20,
        energy_gap_threshold=10.0,
        similarity_tolerance=1e-4,
        minima_energy_tolerance=0.01,
        dedupe_ts=False,
        tag_ts_in_db=True,
    )
    assert len(results) == 1 and results[0]["status"] == "success"
    assert not (tmp_path / "Pt2_ts_results" / "final_unique_ts").exists()
    with get_connection(db_file) as da:
        ts_rows = [
            r
            for r in da.get_all_relaxed_candidates()
            if get_tag(r, "is_transition_state") and get_tag(r, "final_unique_ts")
        ]
    assert len(ts_rows) == 1
    net_meta = json.loads(
        (tmp_path / "Pt2_ts_results" / "ts_network_metadata.json").read_text()
    )
    conn0 = net_meta["ts_connections"][0]
    assert conn0["n_imaginary_modes"] == 1
    assert conn0["saddle_verified"] is True
    assert "ts_mechanism" in conn0


# ---------------------------------------------------------------------------
# GPU MACE end-to-end integration tests (Cu4 / CuAgAu2 + DB persistence)
# ---------------------------------------------------------------------------

_MACE_TS_PARAMS = {
    "calculator": "MACE",
    "calculator_kwargs": {
        "model_name": "mace_matpes_0",
        "default_dtype": "float32",
        "device": "cuda",
    },
}


def _skip_if_torchsim_uses_vesin() -> None:
    import torch_sim.neighbors as _ts_nl

    if _ts_nl.default_batched_nl.__name__ == "vesin_nl_ts":
        pytest.skip("TorchSim is using vesin (broken periodic/tensor API).")


def _write_relaxed_mace_db(
    db_path: Path,
    template: Atoms,
    entries: list[tuple[str, Atoms, float]],
) -> Path:
    """Create a populated, final-tagged ASE-GA DB from pre-relaxed ``(desc, atoms, energy)``."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = create_preparedb(template, db_path, population_size=50)
    energies_by_confid: dict[int, float] = {}
    for desc, atoms, energy in entries:
        cand = atoms.copy()
        cand.calc = None
        db.add_unrelaxed_candidate(cand, description=desc)
        energies_by_confid[int(cand.info["confid"])] = float(energy)
    close_data_connection(db)
    da = DataConnection(str(db_path))
    try:
        while da.get_number_of_unrelaxed_candidates() > 0:
            a = da.get_an_unrelaxed_candidate()
            set_tags(a, raw_score=-energies_by_confid[int(a.info["confid"])])
            da.add_relaxed_step(a)
    finally:
        close_data_connection(da)
    mark_test_minima_as_final(db_path)
    return db_path


@pytest.fixture(scope="module")
def relaxed_cu4_entries() -> list[tuple[str, Atoms, float]]:
    """Relax 4 diverse Cu4 isomers once per module with MACE."""
    _skip_if_torchsim_uses_vesin()
    from ase.optimize import FIRE

    from scgo.calculators.mace_helpers import MACE

    mace_calc = MACE(model_name="mace_matpes_0", default_dtype="float32", device="cuda")
    configs = [
        ("Cu4_tet", [[0, 0, 0], [2.55, 0, 0], [0, 2.55, 0], [0, 0, 2.55]]),
        ("Cu4_sq", [[0, 0, 0], [2.55, 0, 0], [2.55, 2.55, 0], [0, 2.55, 0]]),
        ("Cu4_lin", [[0, 0, 0], [2.55, 0, 0], [5.1, 0, 0], [7.65, 0, 0]]),
        ("Cu4_dist", [[0, 0, 0], [2.55, 0.3, 0], [0.2, 2.55, 0.1], [0.1, -0.1, 2.55]]),
    ]
    relaxed: list[tuple[str, Atoms, float]] = []
    for desc, pos in configs:
        atoms = Atoms("Cu4", positions=pos)
        atoms.center(vacuum=6.0)
        atoms.calc = mace_calc
        FIRE(atoms, logfile=None).run(fmax=0.05, steps=200)
        energy = float(atoms.get_potential_energy())
        atoms.calc = None
        relaxed.append((desc, atoms, energy))
    return relaxed


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
@pytest.mark.slow
@pytest.mark.integration
def test_full_workflow_cu4_mace_database_persistence(
    tmp_path: Path, relaxed_cu4_entries: list[tuple[str, Atoms, float]]
) -> None:
    """End-to-end Cu4 MACE integration test (slow)."""
    import math
    import re

    from scgo.utils.helpers import extract_energy_from_atoms, validate_pair_id
    from tests.constants import MLIP_BARRIER_EV
    from tests.helpers import assert_ts_result_valid

    db_path = _write_relaxed_mace_db(
        tmp_path / "Cu4_searches" / "run_20260203_150000" / "candidates.db",
        Atoms("Cu4"),
        relaxed_cu4_entries,
    )
    minima = load_minima_by_composition(
        str(tmp_path / "Cu4_searches"), composition=["Cu", "Cu", "Cu", "Cu"]
    )
    assert len(minima["Cu4"]) == 4
    energies = [e for e, _ in minima["Cu4"]]
    assert energies == sorted(energies)

    ts_results = run_transition_state_search(
        composition=["Cu", "Cu", "Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params=_MACE_TS_PARAMS,
        seed=42,
        verbosity=0,
        max_pairs=3,
        energy_gap_threshold=float("inf"),
        neb_n_images=5,
        neb_fmax=0.1,
        neb_steps=120,
        neb_perturb_sigma=0.03,
        use_torchsim=True,
        torchsim_params={
            "device": "cuda",
            "mace_model_name": "mace_matpes_0",
            "autobatcher": True,
            "max_steps": 120,
        },
    )
    assert len(ts_results) == 3
    successful = [r for r in ts_results if r["status"] == "success"]
    assert len(successful) >= 1, f"errors: {[r.get('error') for r in ts_results]}"
    for result in successful:
        assert_ts_result_valid(result, barrier_range=MLIP_BARRIER_EV)
        assert re.fullmatch(r"\d+_\d+", str(result["pair_id"]))
        validate_pair_id(result["pair_id"])

    ts_dir = tmp_path / "Cu4_ts_results"
    summary = json.loads((ts_dir / "results_summary.json").read_text())
    network = json.loads((ts_dir / "ts_network_metadata.json").read_text())
    final_summary = json.loads(
        (ts_dir / "final_unique_ts" / "final_unique_ts_summary.json").read_text()
    )
    assert summary["formula"] == network["formula"] == "Cu4"
    assert network["statistics"] == summary["statistics"]
    assert summary["statistics"]["total_ts_found"] == summary["num_successful"] > 0
    unique_ts = final_summary["unique_ts"]
    assert len(unique_ts) > 0

    da_read = DataConnection(str(db_path))
    try:
        all_relaxed = da_read.get_all_relaxed_candidates()
    finally:
        close_data_connection(da_read)
    expected_descs = {d for d, _, _ in relaxed_cu4_entries}
    found_descs = {
        r.info.get("key_value_pairs", {}).get("description") for r in all_relaxed
    }
    assert expected_descs <= found_descs

    matched_ts = []
    for item in unique_ts:
        ts_e, pid = float(item["ts_energy"]), item["pair_id"]
        match = next(
            (
                r
                for r in all_relaxed
                if (
                    r.info.get("key_value_pairs", {}).get("is_transition_state")
                    and (
                        r.info.get("key_value_pairs", {}).get("ts_pair_id") == pid
                        or r.info.get("key_value_pairs", {}).get("pair_id") == pid
                    )
                )
                or (
                    extract_energy_from_atoms(r) is not None
                    and abs(float(extract_energy_from_atoms(r)) - ts_e) < 1e-4  # type: ignore[arg-type]
                )
            ),
            None,
        )
        assert match is not None, f"TS {pid} ({ts_e:.6f} eV) not found in DB"
        matched_ts.append(match)
    for row in matched_ts:
        e = extract_energy_from_atoms(row)
        assert e is not None and math.isfinite(e)


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.reproducibility
def test_ts_search_reproducibility_with_mace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two identical MACE TS workflows produce matching barriers and endpoint energies."""
    _skip_if_torchsim_uses_vesin()
    from scgo.calculators import mace_helpers
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )
    isomer_a = Atoms(
        "CuAgAu2",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.2, 0.0], [1.3, -2.2, 0.0]],
    )
    isomer_a.center(vacuum=6.0)
    isomer_b = Atoms(
        "CuAgAu2",
        positions=[[0.0, 0.0, 0.0], [1.3, 2.2, 0.0], [2.6, 0.0, 0.0], [1.3, -2.2, 0.0]],
    )
    isomer_b.center(vacuum=6.0)
    (e_a, rel_a), (e_b, rel_b) = TorchSimBatchRelaxer(
        device="cuda", mace_model_name="mace_matpes_0", force_tol=0.02, max_steps=100
    ).relax_batch([isomer_a, isomer_b], steps=100)

    def _run(run_name: str) -> list[dict[str, Any]]:
        root = tmp_path / run_name
        _write_relaxed_mace_db(
            root / "AgAu2Cu_searches" / "run_20260203_150000" / "candidates.db",
            Atoms("CuAgAu2"),
            [("isomer_a", rel_a, e_a), ("isomer_b", rel_b, e_b)],
        )
        return run_transition_state_search(
            composition=["Cu", "Ag", "Au", "Au"],
            system_type="gas_cluster",
            output_dir=str(root),
            params=_MACE_TS_PARAMS,
            seed=42,
            verbosity=0,
            max_pairs=1,
            dedupe_minima=False,
            neb_n_images=5,
            neb_fmax=0.2,
            neb_steps=100,
            neb_climb=True,
            use_torchsim=True,
            use_parallel_neb=False,
            torchsim_params={
                "device": "cuda",
                "mace_model_name": "mace_matpes_0",
                "autobatcher": True,
                "max_steps": 100,
            },
        )

    r1, r2 = _run("run1"), _run("run2")
    assert len(r1) == len(r2) == 1
    assert r1[0]["status"] == r2[0]["status"] == "success"
    for key in ("barrier_height", "reactant_energy", "product_energy", "ts_energy"):
        assert r1[0][key] == pytest.approx(r2[0][key], abs=0.01)
