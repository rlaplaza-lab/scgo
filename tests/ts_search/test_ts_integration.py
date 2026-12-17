"""Transition-state search integration tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase_ga.data import DataConnection

from scgo.constants import DEFAULT_ENERGY_TOLERANCE
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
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
    create_cu2_ts_searches_dir,
    create_preparedb,
    mark_test_minima_as_final,
)


class _FakeZeroRelaxer:
    """Lightweight TorchSimBatchRelaxer stand-in returning zero energies and forces."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    def relax_batch(
        self, atoms_list: list[Atoms], steps: int = 0
    ) -> list[tuple[float, Atoms]]:
        _ = steps
        results = []
        for a in atoms_list:
            ra = a.copy()
            ra.arrays["forces"] = np.zeros((len(a), 3))
            results.append((0.0, ra))
        return results

    def relax_neb_bands(self, bands: list[list[Atoms]], **_kwargs: Any) -> list[Any]:
        from ase.calculators.singlepoint import SinglePointCalculator

        from scgo.calculators.torchsim_helpers import NebBandRelaxOutput

        outs = []
        for band in bands:
            imgs = []
            for img in band:
                c = img.copy()
                c.calc = SinglePointCalculator(c, energy=0.0)
                set_tags(c, potential_energy=0.0, raw_score=0.0)
                imgs.append(c)
            outs.append(
                NebBandRelaxOutput(
                    images=imgs,
                    energies=[0.0] * len(imgs),
                    converged=True,
                    final_fmax=0.0,
                    steps_taken=1,
                    force_calls=2,
                )
            )
        return outs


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
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _FakeZeroRelaxer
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


@pytest.mark.slow
def test_run_transition_state_search_parallel_neb_executes(
    monkeypatch: pytest.MonkeyPatch, mock_database_dir: str
) -> None:
    """Ensure run_transition_state_search can run multiple TorchSim NEBs via relax_neb_bands."""
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _FakeZeroRelaxer
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_calculator_class", lambda _n: object
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.resolve_ts_torchsim_flags",
        lambda *_a, **_k: (True, True),
    )

    params = {"calculator": "MACE", "calculator_kwargs": {}}

    results = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=mock_database_dir,
        params=params,
        verbosity=0,
        max_pairs=2,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={"max_steps": 5},
    )

    assert isinstance(results, list)
    assert len(results) > 0
    for r in results:
        assert r.get("use_torchsim") is True
        assert "pair_id" in r
        assert "neb_converged" in r


def test_run_transition_state_search_parallel_neb_forwards_rng_and_perturb(
    monkeypatch: pytest.MonkeyPatch, mock_database_dir: str
) -> None:
    """Parallel NEB path should forward `neb_perturb_sigma` and the shared RNG to `interpolate_path()`."""
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _FakeZeroRelaxer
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

    params = {"calculator": "MACE", "calculator_kwargs": {}}

    seed = 2025
    neb_pert = 0.05

    _ = run_transition_state_search(
        composition=["Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=mock_database_dir,
        params=params,
        verbosity=0,
        max_pairs=1,
        neb_n_images=3,
        neb_fmax=0.5,
        neb_steps=10,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={"max_steps": 5},
        neb_perturb_sigma=neb_pert,
        seed=seed,
    )

    # Ensure our wrapper was invoked and saw the rng + perturb_sigma kwargs
    assert captured, "interpolate_path was not called in parallel NEB path"
    for kw in captured:
        assert "rng" in kw and kw["rng"] is not None
        assert isinstance(kw["rng"], np.random.Generator)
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
    deduped = filter_unique_minima(
        raw_minima, DEFAULT_ENERGY_TOLERANCE, n_top=2, mic=False
    )

    # Energy tolerances may cause 1 or 2 unique minima depending on calculator
    # behavior — assert only that deduplication reduces the number of minima.
    assert len(deduped) < len(raw_minima)

    # Pair counts should not increase after deduplication (usually decrease)
    raw_pairs = select_structure_pairs(raw_minima, use_mic=False)
    dedup_pairs = select_structure_pairs(deduped, use_mic=False)
    assert len(dedup_pairs) <= len(raw_pairs)


def test_interpolate_path_does_not_modify_endpoints() -> None:
    """Interpolation preserves endpoints."""
    import numpy as np

    from scgo.ts_search.transition_state import interpolate_path

    a1 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]])

    # Explicitly disable endpoint alignment so this test continues to
    # verify that interpolate_path() does not mutate endpoint coordinates.
    images = interpolate_path(a1, a2, n_images=3, method="idpp", align_endpoints=False)

    # Smoke assertions: endpoints coordinates preserved and reasonable image count
    assert len(images) == 5
    assert np.allclose(images[0].get_positions(), a1.get_positions())
    assert np.allclose(images[-1].get_positions(), a2.get_positions())


def test_find_transition_state_reports_final_fmax_and_neb_converged(
    tmp_path: Path,
) -> None:
    from ase.calculators.emt import EMT

    from scgo.ts_search.transition_state import find_transition_state

    atoms1 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]])
    atoms1.center(vacuum=5.0)
    atoms2.center(vacuum=5.0)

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

    assert "final_fmax" in res
    assert isinstance(res["final_fmax"], (float, type(None)))
    # Steps taken must be reported when available (or None if ASE optimizer
    # didn't expose the counter).
    assert "steps_taken" in res
    assert isinstance(res["steps_taken"], (int, type(None)))
    if res["steps_taken"] is not None:
        assert res["steps_taken"] >= 0

    # neb_converged must reflect final_fmax < fmax when final_fmax is available
    if res["final_fmax"] is not None:
        # Endpoint-detection may override neb_converged even when final_fmax < fmax
        if res.get("error") and "endpoint" in str(res.get("error")).lower():
            assert res["neb_converged"] is False
        else:
            assert res["neb_converged"] == (res["final_fmax"] < 1e-6)
    else:
        # If final_fmax couldn't be computed we still expect neb_converged to be False
        assert res["neb_converged"] is False


def test_run_transition_state_search_tags_non_ga_db_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tag converged TSs back into minima DBs named 'bh_go.db' or 'simple_go.db'."""
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase_ga.data import DataConnection

    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag

    def _make_db(sub_root: Path, db_name: str) -> str:
        run_dir = sub_root / "Pt2_searches" / "run_20260101_120000"
        run_dir.mkdir(parents=True, exist_ok=True)
        db_path = run_dir / db_name

        db = create_preparedb(Atoms("Pt2"), db_path, population_size=10)

        a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        a1.center(vacuum=5.0)
        a1.info.setdefault("key_value_pairs", {})["raw_score"] = -1.0
        db.add_unrelaxed_candidate(a1, description="pt2_a")

        a2 = Atoms("Pt2", positions=[[0, 0, 0], [1.2, 2.2, 0]])
        a2.center(vacuum=5.0)
        a2.info.setdefault("key_value_pairs", {})["raw_score"] = -1.1
        db.add_unrelaxed_candidate(a2, description="pt2_b")

        da = DataConnection(str(db_path))
        while da.get_number_of_unrelaxed_candidates() > 0:
            a = da.get_an_unrelaxed_candidate()
            a.info.setdefault("key_value_pairs", {})
            a.calc = EMT()
            a.info["key_value_pairs"]["raw_score"] = -a.get_potential_energy()
            da.add_relaxed_step(a)

        mark_test_minima_as_final(db_path)
        return str(db_path)

    def _fake_find_ts(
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
        return {
            "pair_id": pair_id,
            "status": "success",
            "neb_converged": True,
            "n_images": 3,
            "spring_constant": 0.1,
            "reactant_energy": -1.0,
            "product_energy": -0.9,
            "ts_energy": -0.5,
            "barrier_height": 0.5,
            "barrier_forward": 0.5,
            "barrier_reverse": 0.4,
            "error": None,
            "transition_state": ts_atoms,
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        _fake_find_ts,
    )

    for db_name in ("bh_go.db", "simple_go.db"):
        sub_root = tmp_path / db_name.replace(".db", "")
        db_file = _make_db(sub_root, db_name)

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
    from ase import Atoms
    from ase.calculators.emt import EMT

    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag

    def _make_db(db_name: str, dist: float) -> str:
        run_dir = tmp_path / "Pt2_searches" / "run_20260102_120000"
        run_dir.mkdir(parents=True, exist_ok=True)
        db_path = run_dir / db_name

        db = create_preparedb(Atoms("Pt2"), db_path, population_size=10)

        a1 = Atoms("Pt2", positions=[[0, 0, 0], [dist, 0, 0]])
        a1.center(vacuum=5.0)
        a1.info.setdefault("key_value_pairs", {})["raw_score"] = -1.0
        db.add_unrelaxed_candidate(a1, description=f"pt2_{db_name}_a")

        with get_connection(str(db_path)) as da:
            while da.get_number_of_unrelaxed_candidates() > 0:
                a = da.get_an_unrelaxed_candidate()
                a.info.setdefault("key_value_pairs", {})
                a.calc = EMT()
                a.info["key_value_pairs"]["raw_score"] = -a.get_potential_energy()
                da.add_relaxed_step(a)

        mark_test_minima_as_final(db_path)
        return str(db_path)

    bh_db = _make_db("bh_go.db", 2.5)
    simple_db = _make_db("simple_go.db", 2.7)

    def _fake_find_ts(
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
        pos[1] = 0.5 * (pos[1] + prod.get_positions()[1]) + [0.0, 0.25, 0.0]
        ts_atoms.set_positions(pos)
        ts_atoms.calc = None
        return {
            "pair_id": pair_id,
            "status": "success",
            "neb_converged": True,
            "n_images": 3,
            "spring_constant": 0.1,
            "reactant_energy": -1.0,
            "product_energy": -0.9,
            "ts_energy": -0.4,
            "barrier_height": 0.6,
            "barrier_forward": 0.6,
            "barrier_reverse": 0.5,
            "error": None,
            "transition_state": ts_atoms,
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        _fake_find_ts,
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
    """The post-run deposit/connectivity gate bounds the mobile region by the frozen
    prefix (``n_fixed``), not the total slab, for slab-as-search-target system types
    (``surface_adsorbate``).

    For ``surface_adsorbate`` the slab is reordered so fixed layers are ``0..n_fixed-1``
    and the top layers (+ adsorbate) stay mobile. Passing the total slab count as the
    deposit boundary shrinks the mobile region to the adsorbate-only slice, so
    ``n_core_mobile`` (the mobile top-slab count) exceeds the mobile length and every
    result is falsely rejected. The gate must instead forward the fixed prefix.
    """
    from ase.build import fcc111

    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.ts_search.transition_state_run import _apply_surface_ts_geometry_gate

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    n_fixed = int(part.n_fixed)
    total = len(cfg.slab)
    assert n_fixed < total  # mobile top layers exist for this system type

    adsorbate_definition = AdsorbateDefinition(
        core_symbols=list(part.mobile_slab_symbols),
        adsorbate_symbols=["O"],
    )
    mobile = Atoms(
        list(part.mobile_slab_symbols) + ["O"],
        positions=np.zeros(((part.n_mobile_slab) + 1, 3)),
    )
    combined = cfg.slab.copy() + mobile
    combined.set_tags([0] * total + [1] * part.n_mobile_slab + [2] * 1)

    captured: dict[str, int] = {}

    def _fake_deposit(
        atoms: Atoms, n_slab: int, *, surface_normal_axis: int, **kw: Any
    ) -> tuple[bool, str]:
        _ = atoms, surface_normal_axis, kw
        captured["n_slab"] = int(n_slab)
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

    # With the fixed-prefix override the gate must forward n_fixed and not reject.
    _apply_surface_ts_geometry_gate(
        ts_result,
        surface_config=cfg,
        system_type="surface_adsorbate",
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(n_slab_deposit=n_fixed),
    )
    assert captured["n_slab"] == n_fixed
    assert ts_result[0]["status"] == "success"

    # Without the override the gate would fall back to the total slab (the bug).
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
    assert captured["n_slab"] == total
