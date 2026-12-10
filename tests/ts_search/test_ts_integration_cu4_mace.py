"""End-to-end integration test for Cu4 with MACE calculator and database persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from ase import Atoms
from ase.optimize import FIRE
from ase_ga.data import DataConnection

from scgo.ts_search.transition_state_io import load_minima_by_composition
from scgo.ts_search.transition_state_run import run_transition_state_search
from tests.helpers import create_preparedb, mark_test_minima_as_final

# Intentionally excluded from CI/Kaggle: every run selects "not benchmark", and
# Kaggle selects "not benchmark" too. This heavy MACE single-system regression is
# meant for local or scheduled GPU runs only, not default pipelines.
pytestmark = [pytest.mark.requires_mace, pytest.mark.benchmark]

logger = logging.getLogger(__name__)

_VESIN_SKIP_MSG = (
    "TorchSim is using vesin (broken periodic/tensor API). "
    "Use conda env scgo or ensure nvalchemi-toolkit-ops is installed; "
    "uninstall vesin and vesin-torch if present."
)


def _skip_if_torchsim_uses_vesin() -> None:
    import torch_sim.neighbors as _ts_nl

    if _ts_nl.default_batched_nl.__name__ == "vesin_nl_ts":
        pytest.skip(_VESIN_SKIP_MSG)


@pytest.mark.slow
def test_full_workflow_cu4_mace_database_persistence(tmp_path):
    """End-to-end Cu4 MACE integration test (slow)."""
    _skip_if_torchsim_uses_vesin()

    tmpdir_path = Path(tmp_path)
    tmpdir = str(tmpdir_path)

    # Step 1: Create minima database for Cu4 with MACE
    # =================================================
    run_dir = tmpdir_path / "Cu4_searches" / "run_20260203_150000"
    run_dir.mkdir(parents=True)

    db_path = run_dir / "candidates.db"

    # Initialize database
    db = create_preparedb(Atoms("Cu4"), db_path, population_size=50)

    # Initialize MACE calculator for relaxation
    # torch>=2.6 defaults torch.load(weights_only=True), which rejects the
    # pickled MACE checkpoint; use the same scoped patch as production.
    # Imported lazily so UMA/UPET collection does not require mace.
    from mace.calculators import mace_mp

    from scgo.calculators.mace_helpers import torch_load_weights_only_false

    with torch_load_weights_only_false():
        mace_calc = mace_mp(model="small", default_dtype="float32")

    # Add 4 diverse Cu4 configurations
    configs = [
        ("Cu4_tet", [[0, 0, 0], [2.55, 0, 0], [0, 2.55, 0], [0, 0, 2.55]]),
        ("Cu4_sq", [[0, 0, 0], [2.55, 0, 0], [2.55, 2.55, 0], [0, 2.55, 0]]),
        (
            "Cu4_lin",
            [[0, 0, 0], [2.55, 0, 0], [5.1, 0, 0], [7.65, 0, 0]],
        ),
        (
            "Cu4_dist",
            [[0, 0, 0], [2.55, 0.3, 0], [0.2, 2.55, 0.1], [0.1, -0.1, 2.55]],
        ),
    ]

    for i, (desc, pos) in enumerate(configs):
        atoms = Atoms("Cu4", positions=pos)
        atoms.center(vacuum=6.0)
        atoms.calc = mace_calc
        atoms.info["key_value_pairs"] = {"raw_score": -10.0}
        atoms.info["confid"] = i + 1
        db.add_unrelaxed_candidate(atoms, description=desc)

    # Relax all structures with MACE
    da = DataConnection(str(db_path))
    minima_atoms_list = []
    while da.get_number_of_unrelaxed_candidates() > 0:
        a = da.get_an_unrelaxed_candidate()
        a.calc = mace_calc
        # Relax structure with FIRE optimizer
        opt = FIRE(a, logfile=None)
        opt.run(fmax=0.05, steps=200)
        # Update raw_score with relaxed energy
        # ASE GA requires this to be in key_value_pairs
        a.info["key_value_pairs"]["raw_score"] = -a.get_potential_energy()
        da.add_relaxed_step(a)
        minima_atoms_list.append(a.copy())

    # Verify database created
    assert db_path.exists()
    assert len(minima_atoms_list) == 4

    # Tag relaxed minima as final so TS can load them
    mark_test_minima_as_final(db_path)

    # Step 2: Load and verify minima
    # ==============================
    minima = load_minima_by_composition(
        str(tmpdir_path / "Cu4_searches"), composition=["Cu", "Cu", "Cu", "Cu"]
    )
    assert "Cu4" in minima
    assert len(minima["Cu4"]) == 4
    energies = [e for e, _ in minima["Cu4"]]
    assert energies == sorted(energies)

    logger.debug(
        "MINIMA ANALYSIS: %d minima; energies=%s; range=%.4f eV",
        len(minima["Cu4"]),
        [f"{e:.4f}" for e in energies],
        energies[-1] - energies[0],
    )

    # Step 3: Run TS search with MACE
    # ================================
    # Note: ts_params define the calculator (not used directly with TorchSim)
    ts_params = {
        "calculator": "MACE",
        "calculator_kwargs": {
            "model_name": "mace_matpes_0",
            "default_dtype": "float32",
        },
    }

    # TorchSim parameters for GPU-batched NEB
    torchsim_params = {
        "mace_model_name": "mace_matpes_0",
        "autobatcher": True,
        "max_steps": 120,
    }

    ts_results = run_transition_state_search(
        composition=["Cu", "Cu", "Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=tmpdir,
        params=ts_params,
        verbosity=0,
        max_pairs=3,
        energy_gap_threshold=float("inf"),
        neb_n_images=5,
        neb_fmax=0.1,
        neb_steps=120,
        neb_perturb_sigma=0.03,
        use_torchsim=True,  # Required for MACE to avoid calculator sharing issues
        torchsim_params=torchsim_params,
    )

    # Verify results exist
    assert isinstance(ts_results, list)
    assert len(ts_results) > 0

    successful_results = [r for r in ts_results if r["status"] == "success"]
    barriers = [
        r["barrier_height"]
        for r in successful_results
        if r.get("barrier_height") is not None
    ]

    # Assertions to validate results
    assert len(ts_results) == 3, (
        f"Expected 3 NEB runs (max_pairs=3), got {len(ts_results)}"
    )
    # If no successful TS runs were produced, accept environment-dependent
    # failures such as CUDA OOM or endpoint-detection and skip detailed
    # barrier/tagging assertions.
    if not successful_results:
        errs = [str(r.get("error") or "").lower() for r in ts_results]
        if all("out of memory" in e or "outofmemory" in e for e in errs if e):
            pytest.skip(
                "GPU out-of-memory in this environment; cannot validate MACE TS results"
            )
        if any("endpoint" in e for e in errs if e):
            pytest.skip(
                "All NEB runs were endpoint-detected; no successful TS to validate"
            )
        # vesin-torch API mismatch: periodic expects bool but receives tensor
        if any("periodic" in e and "bool" in e and "tensor" in e for e in errs if e):
            pytest.skip(
                "vesin periodic/tensor type mismatch in this environment; "
                "use torch-sim with alchemiops (nvalchemi-toolkit-ops) or avoid vesin"
            )
        # Otherwise fail because there were unexpected errors
        assert False, f"No successful TS runs and unexpected failure reasons: {errs}"

    # If there are successful runs, ensure at least one barrier was calculated
    assert len(barriers) > 0, "Expected at least one energy barrier to be calculated"

    # All barriers should be physically reasonable (0-10 eV for Cu4)
    for barrier in barriers:
        if barrier > 5.0:
            logger.warning(
                "Barrier %.4f eV exceeds typical range; may indicate difficult path or CI variance",
                barrier,
            )
        assert 0 <= barrier <= 10.0, (
            f"Barrier {barrier:.4f} eV is outside reasonable range [0, 10] eV"
        )

    # Step 4: Verify output files exist
    # ==================================
    ts_result_dir = tmpdir_path / "Cu4_ts_results"
    assert ts_result_dir.exists()

    summary_file = ts_result_dir / "results_summary.json"
    assert summary_file.exists()

    with open(summary_file) as f:
        summary = json.load(f)

    assert summary["formula"] == "Cu4"
    # summary['statistics'] is required and must be a dict
    assert "statistics" in summary and isinstance(summary["statistics"], dict)
    stats = summary["statistics"]

    # Step 5: Verify result validity
    # ===============================
    # (Already verified above with detailed logging and assertions)
    # Re-check successful results
    for result in successful_results:
        # Barrier should be non-negative
        barrier = result.get("barrier_height")
        if barrier is not None:
            assert barrier >= -0.01  # Allow small numeric error

        # TS energy checks
        reactant_e = result.get("reactant_energy")
        product_e = result.get("product_energy")
        ts_e = result.get("ts_energy")

        if all(x is not None for x in [reactant_e, product_e, ts_e]):
            min_e = min(reactant_e, product_e)
            assert ts_e >= min_e - 0.1

        # Check metadata fields present
        assert "neb_converged" in result
        assert "n_images" in result
        assert "pair_id" in result
        # Validate pair_id format explicitly
        import re

        pair = result.get("pair_id")
        assert pair is not None and re.fullmatch(r"\d+_\d+", pair), (
            f"Malformed pair_id: {pair!r}"
        )

    # Step 6: Verify network metadata (must be present)
    # ==========================================
    network_file = ts_result_dir / "ts_network_metadata.json"
    assert network_file.exists(), "Expected TS network metadata file to exist"
    with open(network_file) as f:
        network_meta = json.load(f)
    assert network_meta["formula"] == "Cu4"
    assert "ts_connections" in network_meta
    assert "statistics" in network_meta and isinstance(network_meta["statistics"], dict)
    # Ensure consistency between summary and network metadata
    assert network_meta["statistics"]["total_ts_found"] == summary["num_successful"]
    assert network_meta["statistics"] == summary["statistics"]

    # Step 7: Verify ASE database compatibility
    # ==========================================
    da_verify = DataConnection(str(db_path))

    # Read back relaxed candidates and ensure the four expected minima are present
    all_relaxed = da_verify.get_all_relaxed_candidates()

    # Identify minima in the DB by the `description` stored in key_value_pairs
    expected_descriptions = {d for d, _ in configs}
    found_descriptions = {
        r.info.get("key_value_pairs", {}).get("description") for r in all_relaxed
    }

    # Each expected minima description must appear at least once in the DB
    for desc in expected_descriptions:
        assert desc in found_descriptions, (
            f"Minima description '{desc}' not found in DB"
        )

    # Count minima entries (entries matching any expected description)
    minima_entries = [
        r
        for r in all_relaxed
        if r.info.get("key_value_pairs", {}).get("description") in expected_descriptions
    ]
    assert len(minima_entries) >= 4, "Expected at least 4 minima entries in the DB"

    # Verify TS entries (if any unique TS were written) by matching TS energies
    ts_entries = []
    final_ts_summary = (
        ts_result_dir / "final_unique_ts" / "final_unique_ts_summary.json"
    )
    assert final_ts_summary.exists(), "Expected final_unique_ts summary to be present"
    with open(final_ts_summary) as f:
        final_summary = json.load(f)
    unique_ts = final_summary.get("unique_ts", [])

    if summary.get("num_successful", 0) > 0:
        assert len(unique_ts) > 0, (
            "Expected at least one unique TS when num_successful > 0"
        )

    # For each unique TS energy, assert the DB contains a corresponding TS entry
    for item in unique_ts:
        ts_e = float(item.get("ts_energy"))
        pair_id = item.get("pair_id")
        matched = False
        for r in all_relaxed:
            kv = r.info.get("key_value_pairs", {})

            # Prefer explicit persistent marker written by add_ts_to_database()
            if kv.get("is_transition_state") and (
                kv.get("ts_pair_id") == pair_id or kv.get("pair_id") == pair_id
            ):
                matched = True
                ts_entries.append(r)
                break

            raw = kv.get("raw_score")
            from scgo.utils.helpers import extract_energy_from_atoms

            energy = extract_energy_from_atoms(r)
            if raw is not None and abs(raw + ts_e) < 1e-4:
                matched = True
                ts_entries.append(r)
                break
            if energy is not None and abs(energy - ts_e) < 1e-4:
                matched = True
                ts_entries.append(r)
                break

        assert matched, f"TS with energy {ts_e:.6f} eV (pair {pair_id}) not found in DB"

    # Require all unique TS be present in the DB (tagging must succeed)
    assert len(ts_entries) == len(unique_ts)

    # Verify energies are present and finite for minima (and any matched TS)
    import math

    from scgo.utils.helpers import extract_energy_from_atoms

    for retrieved in minima_entries + ts_entries:
        energy = extract_energy_from_atoms(retrieved)
        assert energy is not None
        assert math.isfinite(energy)

    # Step 8: Reload and validate summary
    # ====================================
    with open(summary_file) as f:
        summary_reload = json.load(f)

    assert summary_reload["formula"] == "Cu4"
    assert len(summary_reload["results"]) > 0

    from scgo.utils.helpers import validate_pair_id

    for result in summary_reload["results"]:
        assert "status" in result
        assert "pair_id" in result
        import re

        assert re.fullmatch(r"\d+_\d+", result.get("pair_id")), (
            f"Malformed pair_id in summary: {result.get('pair_id')!r}"
        )
        validate_pair_id(result["pair_id"])

    # Step 9: Verify statistics make sense
    # =====================================
    stats = summary.get("statistics", {})
    if stats:
        assert stats["total_ts_found"] == summary["num_successful"]
        assert stats["converged_ts"] <= stats["total_ts_found"]

        if stats["converged_ts"] > 0:
            assert "min_barrier" in stats
            assert "max_barrier" in stats
            assert stats["min_barrier"] >= -0.01
            assert stats["max_barrier"] >= stats["min_barrier"]


@pytest.mark.slow
@pytest.mark.reproducibility
def test_ts_search_reproducibility_with_mace(tmp_path, monkeypatch):
    """Test that TS search with MACE produces reproducible successful results."""
    _skip_if_torchsim_uses_vesin()
    from scgo.calculators import mace_helpers
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.metadata.atoms import set_tags

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )

    tmpdir_path = Path(tmp_path)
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

    seed_relaxer = TorchSimBatchRelaxer(
        mace_model_name="mace_matpes_0",
        force_tol=0.02,
        max_steps=100,
    )
    (e_a, relaxed_a), (e_b, relaxed_b) = seed_relaxer.relax_batch(
        [isomer_a, isomer_b], steps=100
    )

    def run_ts_workflow(run_name: str):
        campaign_root = tmpdir_path / run_name
        searches_dir = campaign_root / "AgAu2Cu_searches" / "run_20260203_150000"
        searches_dir.mkdir(parents=True)
        db_path = searches_dir / "candidates.db"

        db = create_preparedb(Atoms("CuAgAu2"), db_path, population_size=10)

        energies_by_confid: dict[int, float] = {}
        for desc, seed_atoms, energy in [
            ("isomer_a", relaxed_a, e_a),
            ("isomer_b", relaxed_b, e_b),
        ]:
            atoms = seed_atoms.copy()
            db.add_unrelaxed_candidate(atoms, description=desc)
            energies_by_confid[int(atoms.info["confid"])] = float(energy)

        da = DataConnection(str(db_path))
        while da.get_number_of_unrelaxed_candidates() > 0:
            a = da.get_an_unrelaxed_candidate()
            set_tags(a, raw_score=-energies_by_confid[int(a.info["confid"])])
            da.add_relaxed_step(a)

        mark_test_minima_as_final(db_path)

        ts_params = {
            "calculator": "MACE",
            "calculator_kwargs": {
                "model_name": "mace_matpes_0",
                "default_dtype": "float32",
            },
        }
        torchsim_params = {
            "mace_model_name": "mace_matpes_0",
            "autobatcher": True,
            "max_steps": 100,
        }

        return run_transition_state_search(
            composition=composition,
            system_type="gas_cluster",
            output_dir=str(campaign_root),
            params=ts_params,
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

    results1 = run_ts_workflow("run1")
    results2 = run_ts_workflow("run2")

    assert len(results1) == len(results2) == 1
    for r1, r2 in zip(results1, results2, strict=True):
        assert r1["status"] == "success"
        assert r2["status"] == "success"
        barrier1 = r1.get("barrier_height")
        barrier2 = r2.get("barrier_height")
        assert barrier1 is not None and barrier2 is not None
        assert abs(barrier1 - barrier2) < 0.01, (
            f"Barrier heights differ: {barrier1:.6f} vs {barrier2:.6f}"
        )
        for key in ("reactant_energy", "product_energy", "ts_energy"):
            e1 = r1.get(key)
            e2 = r2.get(key)
            assert e1 is not None and e2 is not None
            assert abs(e1 - e2) < 0.01, f"{key} differs: {e1:.6f} vs {e2:.6f}"
