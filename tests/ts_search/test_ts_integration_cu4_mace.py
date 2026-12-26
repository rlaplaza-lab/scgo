"""End-to-end integration benchmarks for Cu4 / CuAgAu2 with MACE and DB persistence."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.optimize import FIRE
from ase_ga.data import DataConnection

from scgo.metadata.atoms import set_tags
from scgo.ts_search.transition_state_io import load_minima_by_composition
from scgo.ts_search.transition_state_run import run_transition_state_search
from scgo.utils.helpers import extract_energy_from_atoms, validate_pair_id
from tests.helpers import create_preparedb, mark_test_minima_as_final

# Intentionally excluded from CI/Kaggle: every run selects "not benchmark".
pytestmark = [pytest.mark.requires_mace, pytest.mark.benchmark]

_MACE_TS_PARAMS = {
    "calculator": "MACE",
    "calculator_kwargs": {"model_name": "mace_matpes_0", "default_dtype": "float32"},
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
    da = DataConnection(str(db_path))
    while da.get_number_of_unrelaxed_candidates() > 0:
        a = da.get_an_unrelaxed_candidate()
        set_tags(a, raw_score=-energies_by_confid[int(a.info["confid"])])
        da.add_relaxed_step(a)
    mark_test_minima_as_final(db_path)
    return db_path


@pytest.fixture(scope="module")
def relaxed_cu4_entries() -> list[tuple[str, Atoms, float]]:
    """Relax 4 diverse Cu4 isomers once per module with MACE."""
    _skip_if_torchsim_uses_vesin()
    from scgo.calculators.mace_helpers import MACE

    mace_calc = MACE(model_name="mace_matpes_0", default_dtype="float32")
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


@pytest.mark.slow
def test_full_workflow_cu4_mace_database_persistence(
    tmp_path: Path, relaxed_cu4_entries: list[tuple[str, Atoms, float]]
) -> None:
    """End-to-end Cu4 MACE integration test (slow)."""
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
        verbosity=0,
        max_pairs=3,
        energy_gap_threshold=float("inf"),
        neb_n_images=5,
        neb_fmax=0.1,
        neb_steps=120,
        neb_perturb_sigma=0.03,
        use_torchsim=True,
        torchsim_params={
            "mace_model_name": "mace_matpes_0",
            "autobatcher": True,
            "max_steps": 120,
        },
    )
    assert len(ts_results) == 3
    successful = [r for r in ts_results if r["status"] == "success"]
    assert len(successful) >= 1, f"errors: {[r.get('error') for r in ts_results]}"
    for result in successful:
        barrier = result["barrier_height"]
        assert barrier is not None and -0.01 <= barrier <= 10.0
        assert (
            result["ts_energy"]
            >= min(result["reactant_energy"], result["product_energy"]) - 0.1
        )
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

    all_relaxed = DataConnection(str(db_path)).get_all_relaxed_candidates()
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


@pytest.mark.slow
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
        mace_model_name="mace_matpes_0", force_tol=0.02, max_steps=100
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
