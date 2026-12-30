"""Tests for generational TorchSim GA execution, batching, logging, and candidate reads."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase_ga.data import DataConnection
from numpy.random import Generator

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.algorithms import ga_go
from scgo.algorithms.geneticalgorithm_go_torchsim import (
    _build_ga_write_context,
    _read_candidate_batch,
    _write_relaxed_candidate,
)
from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
from scgo.database import close_data_connection, get_connection, setup_database
from scgo.metadata.atoms import get_tag, set_tags
from scgo.system_types import AdsorbateDefinition
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.logging import configure_logging
from tests.helpers import (
    MockRelaxer,
    assert_minima_structurally_valid,
    assert_serial_parallel_offspring_equal,
    create_preparedb,
)


def test_ga_go_generational_smoke(tmp_path: Path, rng: Generator) -> None:
    calc = EMT()
    relaxer = MockRelaxer(max_steps=1)
    minima = ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_go_gen"),
        calculator=calc,
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=1,
        population_size=3,
        niter_local_relaxation=1,
        batch_size=2,
        rng=rng,
    )

    assert_minima_structurally_valid(minima, expected_n_atoms=3)


def test_ga_go_accepts_optimizer(tmp_path: Path, rng: Generator) -> None:
    from ase.optimize import LBFGS

    minima = ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_go_opt"),
        calculator=EMT(),
        niter=1,
        population_size=3,
        niter_local_relaxation=2,
        batch_size=2,
        optimizer=LBFGS,
        verbosity=0,
        rng=rng,
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=3)


def test_ga_go_optimizer_default_is_fire() -> None:
    import inspect

    from ase.optimize import FIRE

    sig_ts = inspect.signature(ga_go)
    assert sig_ts.parameters["optimizer"].default is FIRE


def test_ga_go_offspring_fraction_creates_expected_offspring(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    calc = EMT()
    relaxer = MockRelaxer(max_steps=1)
    counter = {"i": 0}

    def fake_create_pairing(
        atoms_template: Atoms, n_to_optimize: int, _rng_arg: Generator, **kwargs: Any
    ) -> Any:
        _ = kwargs

        class Pairing:
            def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
                _ = parents
                i = counter["i"]
                counter["i"] += 1
                # Distinct clash-free triangles so offspring count is not gated
                # on mutation rescue of coincident fake geometries.
                shift = float(i) * 0.35
                base = [
                    [shift, 0.0, 0.0],
                    [shift + 2.5, 0.0, 0.0],
                    [shift + 1.25, 2.2, 0.0],
                ]
                positions = [base[j % 3] for j in range(n_to_optimize)]
                a = Atoms(
                    symbols=atoms_template.get_chemical_symbols(),
                    positions=positions,
                )
                return a, f"fake:label{i}"

        return Pairing()

    monkeypatch.setattr(ga_mod, "create_ga_pairing", fake_create_pairing)

    population_size = 4
    offs_frac = 0.5
    expected_offspring = math.ceil(population_size * offs_frac)

    outdir = tmp_path / "ga_go_off"
    minima = ga_go(
        composition=["Pt"] * 3,
        output_dir=str(outdir),
        calculator=calc,
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=1,
        population_size=population_size,
        offspring_fraction=offs_frac,
        niter_local_relaxation=1,
        batch_size=None,
        ga_fast_prefilter_enabled=False,
        rng=rng,
    )

    assert isinstance(minima, list)

    db_file = outdir / "ga_go.db"
    with get_connection(str(db_file)) as da:
        rows = da.get_all_relaxed_candidates()
        gen0 = [a for a in rows if get_tag(a, "generation") == 0]
        gen1 = [a for a in rows if get_tag(a, "generation") == 1]

    assert len({a.info.get("confid") for a in gen0}) == population_size
    assert len({a.info.get("confid") for a in gen1}) == expected_offspring


@pytest.mark.reproducibility
@pytest.mark.requires_multicore
@pytest.mark.xdist_group(name="no_nested_pool")
@pytest.mark.parametrize(
    ("seed", "prefix", "n_pt", "offs_frac", "n_relax", "adaptive"),
    [
        pytest.param(1234, "torchsim", 3, 0.67, 1, False, id="pt3_basic"),
        pytest.param(271828, "adaptive", 4, 0.5, 2, True, id="adaptive_pt4"),
    ],
)
def test_ga_go_parallel_offspring_deterministic(
    tmp_path: Path,
    seed: int,
    prefix: str,
    n_pt: int,
    offs_frac: float,
    n_relax: int,
    adaptive: bool,
) -> None:
    kwargs: dict[str, Any] = {
        "composition": ["Pt"] * n_pt,
        "calculator": EMT(),
        "relaxer": MockRelaxer(max_steps=1),
        "niter": 1,
        "population_size": n_pt,
        "offspring_fraction": offs_frac,
        "niter_local_relaxation": n_relax,
        "batch_size": None,
        "verbosity": 0,
        "clean": True,
        "previous_search_glob": ".__scgo_no_prior_runs__/**/*.db",
        **({"use_adaptive_mutations": True} if adaptive else {}),
    }
    assert_serial_parallel_offspring_equal(
        tmp_path,
        seed=seed,
        ga_kwargs=kwargs,
        rtol=0.0,
        atol=1e-12,
        output_suffix_serial=f"{prefix}_single_worker",
        output_suffix_parallel=f"{prefix}_parallel_worker",
    )


class _RecordingRelaxer:
    """Records confid order passed to relax_batch."""

    def __init__(self, max_steps: int | None = None) -> None:
        self.max_steps = max_steps
        self.confid_order: list[int] = []

    def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
        for atoms in batch:
            self.confid_order.append(int(atoms.info.get("confid", -1)))
        return [(float(i) * 0.1, a.copy()) for i, a in enumerate(batch)]


def test_relax_unrelaxed_candidates_sorted_by_confid(
    tmp_path: Path, rng: Generator
) -> None:
    relaxer = _RecordingRelaxer(max_steps=1)
    ga_go(
        composition=["Pt"] * 3,
        output_dir=str(tmp_path / "sorted_relax"),
        calculator=EMT(),
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=1,
        population_size=3,
        offspring_fraction=0.67,
        niter_local_relaxation=1,
        batch_size=2,
        n_jobs_offspring=2,
        rng=rng,
        verbosity=0,
        clean=True,
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert relaxer.confid_order
    assert relaxer.confid_order == sorted(relaxer.confid_order)


def test_offspring_build_context_picklable(rng: Generator) -> None:
    from tests.algorithms.ga_acceptance_helpers import make_gas_offspring_context

    ctx, _atoms_template, _adaptive_config = make_gas_offspring_context(
        positions=[[0.0, 0.0, 0.0]] * 3,
        cell=[10.0, 10.0, 10.0],
        rng=rng,
        use_adaptive=True,
        attach_emt=True,
    )
    unpickled = pickle.loads(pickle.dumps(ctx))
    assert unpickled.n_to_optimize == 3
    assert unpickled.composition == ctx.composition
    assert unpickled.blmin == ctx.blmin
    assert unpickled.system_type == "gas_cluster"
    assert not hasattr(unpickled, "current_mutation_probability")
    assert unpickled.name_map == ctx.name_map
    assert len(unpickled.operators_list) == len(ctx.operators_list)
    assert unpickled.atoms_template.calc is None


def test_ga_go_parallel_offspring_handles_worker_failures(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deterministic worker validation failure in the parallel offspring pool is recovered."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from scgo.exceptions import SCGOValidationError
    from tests.helpers import assert_minima_structurally_valid

    class _ThreadPoolDropIn(ThreadPoolExecutor):
        def __init__(
            self,
            max_workers: int | None = None,
            *,
            mp_context: Any = None,
            initializer: Any = None,
            initargs: tuple[Any, ...] = (),
        ) -> None:
            _ = mp_context
            super().__init__(
                max_workers=max_workers,
                initializer=initializer,
                initargs=initargs,
            )

    base_worker = ga_mod._build_offspring_worker
    lock = threading.Lock()
    state = {"calls": 0, "failures": 0}

    def _flaky_worker(job: dict[str, Any]) -> dict[str, Any]:
        with lock:
            state["calls"] += 1
            should_fail = state["failures"] == 0
            if should_fail:
                state["failures"] += 1
        if should_fail:
            raise SCGOValidationError("synthetic parallel offspring worker failure")
        return base_worker(job)

    monkeypatch.setattr(ga_mod, "ProcessPoolExecutor", _ThreadPoolDropIn)
    monkeypatch.setattr(ga_mod, "_build_offspring_worker", _flaky_worker)

    minima = ga_go(
        composition=["Pt"] * 3,
        output_dir=str(tmp_path / "ga_go_worker_failures"),
        calculator=EMT(),
        relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=0.5,
        niter_local_relaxation=1,
        batch_size=None,
        n_jobs_offspring=2,
        rng=rng,
        verbosity=0,
    )
    assert state["failures"] > 0
    assert state["calls"] > state["failures"]
    assert_minima_structurally_valid(minima, expected_n_atoms=3)


def test_ga_persisted_unconstrained_rows_are_centered(
    tmp_path: Path, rng: Generator
) -> None:
    calc = EMT()
    outdir_ase = tmp_path / "ga_center_ase"
    ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(outdir_ase),
        calculator=calc,
        rng=rng,
        niter=1,
        population_size=3,
        niter_local_relaxation=1,
    )

    with get_connection(str(outdir_ase / "ga_go.db")) as da:
        rows_ase = da.get_all_relaxed_candidates()
    assert rows_ase
    for row in rows_ase:
        bbox_center = 0.5 * (
            row.get_positions().min(axis=0) + row.get_positions().max(axis=0)
        )
        np.testing.assert_allclose(
            bbox_center,
            np.diag(row.get_cell()) / 2.0,
            atol=1e-6,
        )

    outdir_ts = tmp_path / "ga_center_torchsim"
    ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(outdir_ts),
        calculator=calc,
        relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
        niter=1,
        population_size=3,
        niter_local_relaxation=1,
        batch_size=2,
        rng=rng,
    )
    with get_connection(str(outdir_ts / "ga_go.db")) as da:
        rows_ts = da.get_all_relaxed_candidates()
    assert rows_ts
    for row in rows_ts:
        bbox_center = 0.5 * (
            row.get_positions().min(axis=0) + row.get_positions().max(axis=0)
        )
        np.testing.assert_allclose(
            bbox_center,
            np.diag(row.get_cell()) / 2.0,
            atol=1e-6,
        )


def test_relax_unrelaxed_relaxes_when_available_below_max_batch(
    tmp_path: Path,
) -> None:
    """_relax_unrelaxed_candidates relaxes all pending candidates even when available < max_batch."""
    db_path = tmp_path / "ga_relax_stall.db"
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], cell=[10, 10, 10])
    create_preparedb(atoms, db_path, population_size=10)
    da = DataConnection(str(db_path))
    # Insert unrelaxed candidates the same low-level way the GA does so that
    # raw_score survives into key_value_pairs (add_unrelaxed_candidate strips it).
    for k in range(3):
        a = atoms.copy()
        # Non-clashing, connected Pt3 triangle (~2.5 Å sides) so the storage
        # gate (clash + connectivity) passes after the mock relaxer returns it.
        a.positions = [
            [k * 0.1, 0.0, 0.0],
            [2.5 + k * 0.1, 0.0, 0.0],
            [1.25 + k * 0.1, 2.165, 0.0],
        ]
        with da.c:
            gaid = da.c.write(
                a,
                origin="StartingCandidateUnrelaxed",
                relaxed=0,
                generation=0,
                extinct=0,
                description=f"pt3_{k}",
            )
            da.c.update(gaid, gaid=gaid)
            a.info["confid"] = gaid

    # Return relaxed copies with no key_value_pairs so the GA's raw_score
    # fallback (raw_score = -energy) applies, mirroring a real TorchSim relaxer.
    class _StrippedRelaxer:
        def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
            out = []
            for i, a in enumerate(batch):
                ra = Atoms(
                    symbols=a.get_chemical_symbols(),
                    positions=a.get_positions(),
                    cell=a.get_cell(),
                    pbc=a.get_pbc(),
                )
                out.append((float(i) * 0.1, ra))
            return out

    relaxer = _StrippedRelaxer()

    eligible, ineligible, _reasons = ga_mod._relax_unrelaxed_candidates(
        da,
        relaxer,  # type: ignore[arg-type]
        max_batch=10,  # larger than available (3)
        write_ctx=ga_mod._build_ga_write_context(
            composition=["Pt", "Pt", "Pt"],
            system_type="gas_cluster",
            validation=StructureValidationPolicy(),
        ),
    )

    # All 3 unrelaxed candidates must be relaxed despite available < max_batch.
    assert eligible + ineligible == 3
    assert eligible == 3


def test_relax_unrelaxed_ineligible_count_stable_across_write_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite write retries must not double-count ineligible outcomes."""
    import sqlite3

    db_path = tmp_path / "ga_ineligible_retry.db"
    atoms = Atoms(
        "Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]], cell=[10] * 3
    )
    create_preparedb(atoms, db_path, population_size=10)
    da = DataConnection(str(db_path))
    for k in range(2):
        a = atoms.copy()
        a.positions = a.positions + k * 0.1
        with da.c:
            gaid = da.c.write(
                a,
                origin="StartingCandidateUnrelaxed",
                relaxed=0,
                generation=0,
                extinct=0,
                description=f"pt3_{k}",
            )
            da.c.update(gaid, gaid=gaid)
            a.info["confid"] = gaid

    class _DisconnectedRelaxer:
        def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
            out = []
            for i, a in enumerate(batch):
                ra = Atoms(
                    symbols=a.get_chemical_symbols(),
                    positions=[[0, 0, 0], [8, 0, 0], [0, 8, 0]],
                    cell=a.get_cell(),
                    pbc=a.get_pbc(),
                )
                out.append((float(i), ra))
            return out

    real_add = DataConnection.add_relaxed_step
    calls = {"n": 0}

    def flaky_add(self: DataConnection, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_add(self, *args, **kwargs)

    monkeypatch.setattr(DataConnection, "add_relaxed_step", flaky_add)

    eligible, ineligible, reasons = ga_mod._relax_unrelaxed_candidates(
        da,
        _DisconnectedRelaxer(),  # type: ignore[arg-type]
        max_batch=10,
        write_ctx=ga_mod._build_ga_write_context(
            composition=["Pt", "Pt", "Pt"],
            system_type="gas_cluster",
            validation=StructureValidationPolicy(),
        ),
    )
    assert eligible == 0
    assert ineligible == 2
    assert reasons == {"disconnected": 2}
    assert calls["n"] == 3
    rows = da.get_all_relaxed_candidates()
    assert len(rows) == 2
    assert all(not bool(get_tag(row, "ga_eligible", default=False)) for row in rows)


class _BatchSizeRecorder:
    def __init__(self, max_steps: int = 1) -> None:
        self.max_steps = max_steps
        self.batch_sizes: list[int] = []

    def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
        self.batch_sizes.append(len(batch))
        return [(-1.0 - 0.01 * i, a.copy()) for i, a in enumerate(batch)]


def test_per_gen_max_targets_population_when_batch_size_none(
    tmp_path: Path, rng: Generator
) -> None:
    """batch_size=None relaxes all generation offspring in one batch; explicit batch_size caps each call."""
    _ = rng

    rec_none = _BatchSizeRecorder()
    ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "batch_none"),
        calculator=EMT(),
        relaxer=rec_none,  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=1.0,
        niter_local_relaxation=1,
        batch_size=None,
        n_jobs_offspring=1,
        verbosity=0,
        rng=np.random.default_rng(10),
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    # Initial pop (4) + gen 0 offspring (4) in two unchunked calls.
    assert rec_none.batch_sizes == [4, 4]

    rec_capped = _BatchSizeRecorder()
    ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "batch_capped"),
        calculator=EMT(),
        relaxer=rec_capped,  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=1.0,
        niter_local_relaxation=1,
        batch_size=2,
        n_jobs_offspring=1,
        verbosity=0,
        rng=np.random.default_rng(10),
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert max(rec_capped.batch_sizes) <= 2
    assert sum(rec_capped.batch_sizes) == 8


def test_ga_fast_prefilter_disabled_runs_real_pairing(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ga_fast_prefilter_enabled=False still passes real blmin to CutAndSplicePairing."""
    seen_blmins: list[dict[Any, Any]] = []
    real_create_pairing = ga_mod.create_ga_pairing

    def _spy_pairing(*args: Any, **kwargs: Any) -> Any:
        seen_blmins.append(dict(kwargs.get("blmin") or {}))
        return real_create_pairing(*args, **kwargs)

    monkeypatch.setattr(ga_mod, "create_ga_pairing", _spy_pairing)
    timings: list[dict[str, Any]] = []
    minima = ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_no_prefilter"),
        calculator=EMT(),
        relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=0.5,
        niter_local_relaxation=1,
        ga_fast_prefilter_enabled=False,
        n_jobs_offspring=1,
        verbosity=0,
        timing_collector=timings,
        rng=rng,
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert len(minima) >= 1
    assert seen_blmins and all(len(b) > 0 for b in seen_blmins)
    assert timings and timings[-1]["counters"]["offspring_created"] >= 1


def test_ga_batch_size_smaller_than_offspring_drains_and_chunks_flush(
    tmp_path: Path,
) -> None:
    """batch_size < n_offspring drains every generation in chunks and never bypasses batch_size."""
    from ase_ga.data import DataConnection

    from scgo.database import close_data_connection

    recorder = _BatchSizeRecorder()
    out_dir = tmp_path / "ga_drain"
    timings: list[dict[str, Any]] = []
    minima = ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(out_dir),
        calculator=EMT(),
        relaxer=recorder,  # type: ignore[arg-type]
        niter=2,
        population_size=5,
        offspring_fraction=1.0,  # n_offspring=5 > batch_size=2
        niter_local_relaxation=1,
        batch_size=2,
        n_jobs_offspring=1,
        verbosity=0,
        timing_collector=timings,
        rng=np.random.default_rng(7),
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert len(minima) >= 1
    assert recorder.batch_sizes
    assert max(recorder.batch_sizes) <= 2
    assert (
        timings[-1]["counters"]["offspring_relaxed"]
        == timings[-1]["counters"]["offspring_created"]
    )

    da = DataConnection(str(out_dir / "ga_go.db"))
    try:
        assert ga_mod._read_candidate_batch(da, None) == []
    finally:
        close_data_connection(da, log_errors=False)


def test_write_relaxed_candidate_persists_metadata_and_forces(
    tmp_path: Path,
) -> None:
    """_write_relaxed_candidate writes metadata when generation/run_id are None and preserves forces."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase_ga.data import DataConnection

    from scgo.database import close_data_connection
    from tests.helpers import create_preparedb

    db_path = tmp_path / "write_cand.db"
    template = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    create_preparedb(template, db_path, population_size=5)
    da = DataConnection(str(db_path))
    try:
        write_ctx = ga_mod._build_ga_write_context(
            n_slab=0,
            n_frozen_prefix=0,
            composition=["Pt", "Pt", "Pt"],
            adsorbate_definition=None,
            system_type="gas_cluster",
            surface_mode=False,
            surface_config=None,
            validation=StructureValidationPolicy(),
        )
        # Case 1: forces on relaxed.arrays["forces"] with generation=None, run_id=None
        orig1 = template.copy()
        orig1.info = {"key_value_pairs": {}, "data": {}}
        da.add_unrelaxed_candidate(orig1, description="test: c1")
        rel1 = orig1.copy()
        expected_f1 = np.array([[0.1, -0.2, 0.3], [0.0, 0.1, -0.1], [-0.1, 0.1, -0.2]])
        rel1.arrays["forces"] = expected_f1.copy()
        err1 = ga_mod._write_relaxed_candidate(
            da, orig1, rel1, -10.5, write_ctx, generation=None, run_id=None
        )
        assert err1 is None
        assert get_tag(orig1, "system_type") == "gas_cluster"
        np.testing.assert_allclose(orig1.get_forces(), expected_f1)

        # Case 2: forces on relaxed.calc.results["forces"]
        orig2 = template.copy()
        orig2.info = {"key_value_pairs": {}, "data": {}}
        da.add_unrelaxed_candidate(orig2, description="test: c2")
        rel2 = orig2.copy()
        expected_f2 = np.array([[0.4, 0.0, 0.0], [-0.2, 0.2, 0.0], [-0.2, -0.2, 0.0]])
        rel2.calc = SinglePointCalculator(rel2, energy=-11.0, forces=expected_f2)
        err2 = ga_mod._write_relaxed_candidate(
            da, orig2, rel2, -11.0, write_ctx, generation=None, run_id=None
        )
        assert err2 is None
        assert get_tag(orig2, "system_type") == "gas_cluster"
        np.testing.assert_allclose(orig2.get_forces(), expected_f2)
    finally:
        close_data_connection(da, log_errors=False)


def test_offspring_worker_reuses_pairing_across_epochs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Advancing operators_epoch refreshes weights without rebuilding pairing/operators."""
    from tests.algorithms.ga_acceptance_helpers import make_gas_offspring_context

    ctx, tmpl, adaptive0 = make_gas_offspring_context(
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        cell=[15.0, 15.0, 15.0],
        use_adaptive=True,
        fast_prefilter_enabled=True,
    )
    name_map = ctx.name_map
    adaptive1 = dict(adaptive0)
    adaptive1["rattle_strength"] = 0.91
    adaptive1["operator_weights"] = {
        **dict(adaptive0["operator_weights"]),
        "rattle": 2.5,
        "rotational": 0.01,
    }
    adaptive2 = dict(adaptive0)
    adaptive2["rattle_strength"] = 0.27
    adaptive2["operator_weights"] = {
        **dict(adaptive0["operator_weights"]),
        "rattle": 0.05,
        "rotational": 2.5,
    }
    ga_mod._OFFSPRING_WORKER_STATE.clear()
    try:
        ga_mod._load_offspring_worker_state(ctx)
        initial_pairing = ga_mod._OFFSPRING_WORKER_STATE["pairing"]

        load_calls = {"n": 0}
        real_load = ga_mod._load_offspring_worker_state

        def _spy_load(c: Any) -> Any:
            load_calls["n"] += 1
            return real_load(c)

        monkeypatch.setattr(ga_mod, "_load_offspring_worker_state", _spy_load)

        p1 = tmpl.copy()
        p1.info = {"confid": 1, "key_value_pairs": {}, "data": {}}
        p2 = tmpl.copy()
        p2.positions += 0.1
        p2.info = {"confid": 2, "key_value_pairs": {}, "data": {}}

        rattle_idx = name_map["rattle"]
        rot_idx = name_map["rotational"]

        for epoch, cfg in [(1, adaptive1), (1, adaptive1)]:
            ga_mod._ensure_offspring_worker_state(ctx)
            ga_mod._build_offspring_worker(
                {
                    "index": 0,
                    "a1": p1.copy(),
                    "a2": p2.copy(),
                    "mobile_only": False,
                    "mutation_only": False,
                    "task_seed": 123 + epoch,
                    "operators_epoch": epoch,
                    "adaptive_config": cfg,
                    "current_mutation_probability": 0.0,
                }
            )
        weights_epoch1 = list(ga_mod._OFFSPRING_WORKER_STATE["mutation_weights"])
        rattle_op = ga_mod._OFFSPRING_WORKER_STATE["operators"][rattle_idx]
        assert rattle_op.rattle_strength == pytest.approx(0.91)
        assert weights_epoch1[rattle_idx] > weights_epoch1[rot_idx]

        ga_mod._ensure_offspring_worker_state(ctx)
        ga_mod._build_offspring_worker(
            {
                "index": 0,
                "a1": p1.copy(),
                "a2": p2.copy(),
                "mobile_only": False,
                "mutation_only": False,
                "task_seed": 125,
                "operators_epoch": 2,
                "adaptive_config": adaptive2,
                "current_mutation_probability": 0.0,
            }
        )
        weights_epoch2 = list(ga_mod._OFFSPRING_WORKER_STATE["mutation_weights"])
        assert rattle_op.rattle_strength == pytest.approx(0.27)
        assert weights_epoch2[rot_idx] > weights_epoch2[rattle_idx]
        assert weights_epoch2 != weights_epoch1

        assert load_calls["n"] == 0
        assert ga_mod._OFFSPRING_WORKER_STATE["pairing"] is initial_pairing
        assert ga_mod._OFFSPRING_WORKER_STATE["operators_epoch"] == 2
    finally:
        ga_mod._OFFSPRING_WORKER_STATE.clear()


def test_ga_go_restores_caller_relaxer_attributes(
    tmp_path: Path, rng: Generator
) -> None:
    """Caller-supplied relaxer attributes are restored in finally after ga_go."""
    relaxer = AseBatchRelaxer(
        EMT(),
        max_steps=99,
        target_point_group="Oh",
        symmetry_tol=0.123,
    )
    ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_restore_relaxer"),
        calculator=EMT(),
        relaxer=relaxer,
        niter=1,
        population_size=3,
        niter_local_relaxation=2,
        n_jobs_offspring=1,
        verbosity=0,
        rng=rng,
        previous_search_glob=".__scgo_no_prior_runs__/**/*.db",
    )
    assert relaxer.max_steps == 99
    assert relaxer.target_point_group == "Oh"
    assert relaxer.symmetry_tol == pytest.approx(0.123)


def test_ga_go_reports_mutation_counters(tmp_path: Path, rng: Generator) -> None:
    """Offspring workers expose mutation request/application counters."""
    payloads: list[dict[str, Any]] = []
    calc = EMT()
    relaxer = MockRelaxer(max_steps=1)
    minima = ga_go(
        composition=["Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_go_mut_counters"),
        calculator=calc,
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=2,
        population_size=4,
        niter_local_relaxation=1,
        batch_size=2,
        use_adaptive_mutations=False,
        mutation_probability=1.0,
        rng=rng,
        timing_collector=payloads,
    )
    assert len(minima) >= 1
    assert payloads, "timing collector received no payload"
    counters = payloads[-1]["counters"]
    assert counters["offspring_attempts_total"] > 0
    assert counters["offspring_created"] > 0
    assert counters["offspring_mutations_requested"] > 0
    assert (
        0
        < counters["offspring_mutations_applied"]
        <= counters["offspring_mutations_requested"]
    )


def test_ga_flush_forwards_freeze_core_geometry_and_restores_preserve_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Post-loop GA flush forwards freeze_core_geometry=True and restores caller preserve_frame."""
    seen_freeze_flags: list[bool] = []
    real_relax_unrelaxed = ga_mod._relax_unrelaxed_candidates

    def _spy_relax_unrelaxed(*args: Any, **kwargs: Any) -> Any:
        write_ctx = kwargs.get("write_ctx")
        seen_freeze_flags.append(
            bool(getattr(write_ctx, "freeze_core_geometry", False))
        )
        return real_relax_unrelaxed(*args, **kwargs)

    monkeypatch.setattr(ga_mod, "_relax_unrelaxed_candidates", _spy_relax_unrelaxed)

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    oh_template = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    ref_core = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[16.0, 16.0, 16.0],
    )
    caller_relaxer = AseBatchRelaxer(
        EMT(),
        force_tol=0.2,
        max_steps=3,
        preserve_frame=False,
    )
    ga_mod.ga_go(
        ["Pt", "Pt", "Pt", "O", "H"],
        str(tmp_path),
        np.random.default_rng(7),
        EMT(),
        niter=1,
        population_size=3,
        niter_local_relaxation=3,
        n_jobs_population_init=1,
        n_jobs_offspring=1,
        relaxer=caller_relaxer,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=oh_template,
        freeze_core_geometry=True,
        reference_core=ref_core,
        verbosity=0,
    )
    assert len(seen_freeze_flags) >= 1
    assert all(seen_freeze_flags)
    assert caller_relaxer.preserve_frame is False


def test_ga_go_offspring_logging_levels(
    tmp_path: Path,
    rng: Generator,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Verbosity 1 shows phase summaries; verbosity 2 adds per-offspring detail."""
    calc = EMT()
    relaxer = MockRelaxer(max_steps=1)
    outdir_v1 = tmp_path / "ga_go_log_v1"

    configure_logging(1)
    minima = ga_go(
        composition=["Pt"] * 3,
        output_dir=str(outdir_v1),
        calculator=calc,
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=0.5,
        niter_local_relaxation=1,
        batch_size=None,
        rng=rng,
        verbosity=1,
    )
    assert isinstance(minima, list)
    captured_v1 = capfd.readouterr().out
    assert "Population initialization" in captured_v1
    assert "--- Generation 1 ---" in captured_v1
    assert "Crossover:" in captured_v1
    assert "Mutation:" in captured_v1
    assert "Offspring:" in captured_v1
    assert "Relaxation:" in captured_v1
    assert "Offspring rejected by system_type validation" not in captured_v1
    assert "Selected parents for pairing" not in captured_v1
    assert "Pairing produced child" not in captured_v1

    configure_logging(2)
    outdir_v2 = tmp_path / "ga_go_log_v2"
    minima = ga_go(
        composition=["Pt"] * 3,
        output_dir=str(outdir_v2),
        calculator=calc,
        relaxer=relaxer,  # type: ignore[arg-type]
        niter=1,
        population_size=4,
        offspring_fraction=0.5,
        niter_local_relaxation=1,
        batch_size=None,
        rng=rng,
        verbosity=2,
    )
    assert isinstance(minima, list)
    captured_v2 = capfd.readouterr().out
    assert "--- Generation 1 ---" in captured_v2
    assert "Crossover:" in captured_v2
    assert "Offspring 1:" in captured_v2 or "Offspring 2:" in captured_v2
    assert "Generation 1 offspring loop: n_offspring=" not in captured_v2
    assert "Offspring rejected by system_type validation" not in captured_v2


def _make_unrelaxed_db(
    tmp_path: Path, name: str, n_cands: int, *, reverse_scores: bool = False
) -> tuple[DataConnection, Atoms]:
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / name
    prep = create_preparedb(pt2, db_path, population_size=max(4, n_cands * 2))
    for i in range(n_cands):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(n_cands - i if reverse_scores else i + 1))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")
    return DataConnection(str(db_path)), pt2


def _add_relaxed_step(da: DataConnection, template: Atoms, gaid: int) -> None:
    rel = template.copy()
    rel.info["confid"] = gaid
    rel.info["key_value_pairs"] = {"raw_score": -1.0}
    rel.info["data"] = {}
    rel.calc = SinglePointCalculator(rel, energy=-1.0)
    da.add_relaxed_step(rel)


def test_read_candidate_batch_excludes_relaxed_gaid_and_respects_to_take(
    tmp_path: Path,
) -> None:
    da, pt2 = _make_unrelaxed_db(tmp_path, "candidates.db", 2)
    assert len(_read_candidate_batch(da, to_take=1)) == 1
    batch = _read_candidate_batch(da, to_take=10)
    assert len(batch) == 2
    gaid = int(batch[0].info["confid"])
    _add_relaxed_step(da, pt2, gaid)

    assert list(da.c.select(relaxed=0, gaid=gaid))
    remaining = _read_candidate_batch(da, to_take=10)
    assert len(remaining) == 1
    assert int(remaining[0].info["confid"]) != gaid


def test_read_candidate_batch_none_and_sorted_by_gaid(tmp_path: Path) -> None:
    """to_take=None returns every unrelaxed gaid sorted by gaid."""
    da, _pt2 = _make_unrelaxed_db(tmp_path, "all_pending.db", 5, reverse_scores=True)
    batch = _read_candidate_batch(da, to_take=None)
    assert len(batch) == 5
    confids = [int(a.info["confid"]) for a in batch]
    assert confids == sorted(confids)


def test_read_candidate_batch_uses_filtered_sql_without_full_table_scan(
    tmp_path: Path,
) -> None:
    """_read_candidate_batch uses filtered SQL (no da.c.select scan) and loads only taken blobs."""
    da, pt2 = _make_unrelaxed_db(tmp_path, "meta.db", 4)
    all_pending = _read_candidate_batch(da, to_take=None)
    _add_relaxed_step(da, pt2, int(all_pending[0].info["confid"]))

    get_atoms_calls: list[int] = []
    real_get_atoms = da.get_atoms

    def _spy_get_atoms(row_id: int, *args: Any, **kwargs: Any) -> Atoms:
        get_atoms_calls.append(int(row_id))
        return real_get_atoms(row_id, *args, **kwargs)

    real_select = da.c.select

    def _forbid_full_select(*args: Any, **kwargs: Any) -> Any:
        if not args:
            raise AssertionError(
                "SQLite _read_candidate_batch must not run a full-table da.c.select()"
            )
        return real_select(*args, **kwargs)

    with (
        patch.object(da.c, "select", side_effect=_forbid_full_select),
        patch.object(da, "get_atoms", side_effect=_spy_get_atoms),
    ):
        batch = _read_candidate_batch(da, to_take=2)

    assert len(batch) == 2
    assert len(get_atoms_calls) == 2


def test_read_candidate_batch_excludes_many_relaxed_gaids(tmp_path: Path) -> None:
    """With many already-relaxed gaids, only genuinely pending ones are returned."""
    da, pt2 = _make_unrelaxed_db(tmp_path, "many_relaxed.db", 8)
    all_unrelaxed = _read_candidate_batch(da, to_take=None)
    assert len(all_unrelaxed) == 8
    for cand in all_unrelaxed[:6]:
        _add_relaxed_step(da, pt2, int(cand.info["confid"]))

    remaining = _read_candidate_batch(da, to_take=None)
    assert len(remaining) == 2
    remaining_gaids = {int(a.info["confid"]) for a in remaining}
    relaxed_gaids = {int(c.info["confid"]) for c in all_unrelaxed[:6]}
    assert remaining_gaids.isdisjoint(relaxed_gaids)


def test_use_adaptive_mutations_false_keeps_weights_constant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F36/T12: use_adaptive_mutations=False must not adapt weights via operator_credit."""
    from ase.calculators.emt import EMT

    from scgo.algorithms import ga_operators
    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod
    from scgo.algorithms.geneticalgorithm_go_torchsim import ga_go
    from scgo.utils.rng_helpers import ensure_rng

    seen_credits: list[object] = []
    orig_compute = ga_operators.compute_mutation_weights

    def _spy_compute(operators_list, name_map, adaptive_config, **kwargs):
        seen_credits.append(adaptive_config.get("operator_credit"))
        return orig_compute(operators_list, name_map, adaptive_config, **kwargs)

    monkeypatch.setattr(ga_mod, "compute_mutation_weights", _spy_compute)
    ga_go(
        composition=["Pt", "Pt", "Pt", "Pt"],
        output_dir=str(tmp_path / "ga_fixed"),
        rng=ensure_rng(7),
        calculator=EMT(),
        niter=2,
        fmax=0.5,
        niter_local_relaxation=5,
        population_size=4,
        offspring_fraction=0.5,
        mutation_probability=0.5,
        n_jobs_population_init=1,
        n_jobs_offspring=1,
        early_stopping_niter=0,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        use_adaptive_mutations=False,
    )

    assert seen_credits
    assert all(c is None for c in seen_credits)


def test_build_offspring_jobs_short_circuits_single_member_and_single_frag_frozen_core() -> (
    None
):
    """1-member pop skips get_two_candidates; single-frag freeze_core forces unary mutation."""
    from types import SimpleNamespace
    from typing import cast

    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        _build_offspring_jobs_for_wave,
        _OffspringWaveState,
    )
    from scgo.system_types import AdsorbateDefinition

    sole = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    calls = {"n": 0}

    def _get_two(**_k: Any) -> Any:
        calls["n"] += 1
        return None

    pop = SimpleNamespace(pop=[sole], get_two_candidates=_get_two)
    offspring_ctx = SimpleNamespace(
        system_type="surface",
        n_slab=0,
        n_frozen_prefix=0,
        adsorbate_definition=None,
        freeze_core_geometry=False,
        validation=SimpleNamespace(
            target_point_group=None,
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
    )
    state = _OffspringWaveState()
    jobs = _build_offspring_jobs_for_wave(
        jobs_target=3,
        population=cast(Any, pop),
        offspring_ctx=cast(Any, offspring_ctx),
        rng=np.random.default_rng(0),
        generation=0,
        state=state,
        adaptive_config={"unary_offspring_fraction": 0.0},
        current_mutation_probability=0.4,
    )
    assert len(jobs) == 3
    assert calls["n"] == 0  # Short-circuited without spamming get_two_candidates!
    assert all(j["mutation_only"] and j["forced_mutation_only"] for j in jobs)
    assert state.parents_exhausted is False

    # 2-member pop with freeze_core_geometry=True and 1 adsorbate fragment forces unary
    p2 = sole.copy()
    pop2 = SimpleNamespace(pop=[sole, p2], get_two_candidates=lambda **_k: (sole, p2))
    fc_ctx = SimpleNamespace(
        system_type="gas_cluster_adsorbate",
        n_slab=0,
        n_frozen_prefix=0,
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        freeze_core_geometry=True,
        validation=offspring_ctx.validation,
    )
    jobs_fc = _build_offspring_jobs_for_wave(
        jobs_target=2,
        population=cast(Any, pop2),
        offspring_ctx=cast(Any, fc_ctx),
        rng=np.random.default_rng(1),
        generation=0,
        state=_OffspringWaveState(),
        adaptive_config={"unary_offspring_fraction": 0.0},
        current_mutation_probability=0.4,
    )
    assert len(jobs_fc) == 2
    assert all(j["mutation_only"] and j["forced_mutation_only"] for j in jobs_fc)


def test_forced_mutation_only_does_not_cross_sole_member_when_unary_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-member forced_mutation_only falls back to mutation selector, never crossing (sole, sole)."""
    from types import SimpleNamespace

    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod

    sole = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    mutated_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])

    class _ForbidPairing:
        def get_new_individual(self, _parents: list[Atoms]) -> tuple[Atoms | None, str]:
            raise AssertionError("must not cross (sole, sole) on forced_mutation_only")

    class _DummyOp:
        rng = np.random.default_rng(0)

    static_ctx = SimpleNamespace(
        system_type="gas_cluster",
        composition=["Pt", "Pt"],
        n_slab=0,
        n_frozen_prefix=0,
        use_mic=False,
        blmin={},
        fast_prefilter_enabled=False,
        freeze_core_geometry=False,
        reference_core_positions=None,
        freeze_adsorbate_internal_geometry=False,
        adsorbate_definition=None,
        adsorbate_fragment_templates=None,
        surface_config=None,
        validation=SimpleNamespace(
            target_point_group=None,
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
        allow_cluster_fragmentation=True,
        connectivity_factor=1.5,
        enforce_adsorbate_subgraph_integrity=False,
        allow_adsorbate_surface_detachment=True,
        min_distance_factor=0.5,
    )
    monkeypatch.setattr(
        ga_mod,
        "_OFFSPRING_WORKER_STATE",
        {
            "static_ctx": static_ctx,
            "operators_epoch": 1,
            "pairing": _ForbidPairing(),
            "operators": [_DummyOp()],
            "name_map": {"breathing": 0},
            "index_to_name": {0: "breathing"},
            "mutation_weights": [1.0],
        },
    )
    monkeypatch.setattr(
        ga_mod, "apply_unary_exploration", lambda *_a, **_k: (None, ["rattle"])
    )
    monkeypatch.setattr(ga_mod, "validate_minimum_structure", lambda *_a, **_k: None)

    job = {
        "index": 0,
        "a1": sole.copy(),
        "a2": sole.copy(),
        "mobile_only": False,
        "mutation_only": True,
        "forced_mutation_only": True,
        "task_seed": 123,
        "operators_epoch": 1,
        "adaptive_config": {},
        "current_mutation_probability": 0.4,
    }

    # Fallback mutation succeeds without ever calling pairing.
    monkeypatch.setattr(
        ga_mod,
        "draw_successful_mutation",
        lambda *_a, **_k: (mutated_atoms.copy(), ["breathing"]),
    )
    ok_res = ga_mod._build_offspring_worker(job)
    assert ok_res["child"] is not None
    assert ok_res["mutation_applied"] is True
    assert ok_res["mutation_operator"] == "breathing"

    # Fallback mutation also fails -> returns mutation_failed without calling pairing.
    monkeypatch.setattr(
        ga_mod,
        "draw_successful_mutation",
        lambda *_a, **_k: (None, ["breathing"]),
    )
    fail_res = ga_mod._build_offspring_worker(job)
    assert fail_res["child"] is None
    assert fail_res["failure_reason"] == "mutation_failed"


def test_gpu_relax_result_propagates_relax_steps() -> None:
    """GpuRelaxWorker propagates relaxer.last_batch_relax_steps onto GpuRelaxResult."""
    from scgo.algorithms.ga_cpu_gpu_pipeline import (
        GpuRelaxResult,
        GpuRelaxWorker,
        run_double_buffered_with_worker,
    )

    class _StepTrackingRelaxer:
        def __init__(self) -> None:
            self.last_batch_relax_steps: list[int] = []

        def relax_batch(self, atoms_list: list[Atoms]) -> list[tuple[float, Atoms]]:
            self.last_batch_relax_steps = [4, 7][: len(atoms_list)]
            return [(-1.0, a.copy()) for a in atoms_list]

    worker = GpuRelaxWorker(_StepTrackingRelaxer())
    committed: list[GpuRelaxResult] = []
    waves: list[list[Atoms] | None] = [
        [
            Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
            Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]]),
        ],
        None,
    ]
    try:
        run_double_buffered_with_worker(
            worker=worker,
            produce_wave=lambda: waves.pop(0) if waves else None,
            prepare_batch=lambda items: items,
            commit_result=committed.append,
        )
    finally:
        worker.shutdown()

    assert len(committed) == 1
    assert committed[0].relax_steps == [4, 7]


def test_write_relaxed_candidate_overwrites_stale_energy_tags(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    da = setup_database(tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms)
    try:
        orig = pt2_atoms.copy()
        orig.info["data"] = {}
        set_tags(orig, raw_score=-999.0, potential_energy=999.0)
        da.add_unrelaxed_candidate(orig, description="mutation: init")

        relaxed = pt2_atoms.copy()
        set_tags(relaxed, relaxation_steps=3, potential_energy=123.0, raw_score=-123.0)
        ctx = _build_ga_write_context(
            n_slab=0,
            n_frozen_prefix=0,
            composition=["Pt", "Pt"],
            adsorbate_definition=None,
            system_type="gas_cluster",
            surface_mode=False,
            surface_config=None,
            validation=StructureValidationPolicy(),
        )
        err = _write_relaxed_candidate(da, orig, relaxed, -3.25, ctx, generation=1)
        assert err is None
        row = next(da.c.select(relaxed=1))
        assert float(row.get("potential_energy")) == pytest.approx(-3.25)
        assert float(row.get("raw_score")) == pytest.approx(3.25)
        assert int(row.get("relaxation_steps")) == 3
    finally:
        close_data_connection(da)


def test_write_relaxed_candidate_rejects_penalty_energy_and_frozen_core_failure(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """PENALTY_ENERGY is marked ga_eligible=False and fails bare-core template resolution."""
    from types import SimpleNamespace

    from scgo.constants import PENALTY_ENERGY
    from scgo.exceptions import SCGORuntimeError

    da = setup_database(tmp_path, "ga_pen.db", pt2_atoms, initial_candidate=pt2_atoms)
    try:
        orig = pt2_atoms.copy()
        orig.info["data"] = {}
        da.add_unrelaxed_candidate(orig, description="mutation: init")
        ctx = _build_ga_write_context(
            composition=["Pt", "Pt"],
            system_type="gas_cluster",
            validation=StructureValidationPolicy(),
        )
        assert (
            _write_relaxed_candidate(
                da, orig, pt2_atoms.copy(), PENALTY_ENERGY, ctx, generation=1
            )
            == "penalty relaxation energy"
        )
        assert bool(next(da.c.select(relaxed=1)).get("ga_eligible")) is False
    finally:
        close_data_connection(da)

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O"],
        adsorbate_fragment_lengths=[1],
    )
    penalty_relaxer = SimpleNamespace(
        relax_batch=lambda batch: [(PENALTY_ENERGY, a.copy()) for a in batch]
    )
    with pytest.raises(SCGORuntimeError, match="bare core template"):
        ga_mod._resolve_frozen_core_template(
            reference_core=None,
            adsorbate_definition=ads_def,
            surface_mode=False,
            surface_config=None,
            slab_ref=None,
            n_slab=0,
            blmin={(78, 78): 1.9},
            vacuum=6.0,
            rng=np.random.default_rng(0),
            active_relaxer=penalty_relaxer,  # type: ignore[arg-type]
        )


def test_read_candidate_batch_strict_run_id_isolation(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """_read_candidate_batch(run_id=...) skips both other run_ids and untagged rows."""
    db_path = tmp_path / "run_id_iso.db"
    create_preparedb(pt2_atoms, db_path, population_size=6)
    da = DataConnection(str(db_path))
    try:
        with da.c:
            for tag_rid in (None, "run_a", "run_b"):
                kvp: dict[str, Any] = {"relaxed": 0, "extinct": 0}
                if tag_rid is not None:
                    kvp["run_id"] = tag_rid
                gaid = da.c.write(pt2_atoms.copy(), **kvp)
                da.c.update(gaid, gaid=gaid)
        batch_b = ga_mod._read_candidate_batch(da, None, run_id="run_b")
        assert len(batch_b) == 1 and get_tag(batch_b[0], "run_id") == "run_b"
    finally:
        close_data_connection(da)


def test_ga_passes_full_n_slab_to_relaxer_on_slab_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slab-search GA must pass full n_slab (not n_fixed) to AseBatchRelaxer/_configured_relaxer."""
    from scgo.algorithms.search_context import resolve_validation_n_slab_deposit
    from tests.helpers import make_pt111_surface_config

    cfg = make_pt111_surface_config(
        size=(2, 2, 2), fix_all_slab_atoms=False, n_fix_bottom_slab_layers=1
    )
    assert resolve_validation_n_slab_deposit("surface", surface_config=cfg) == 4
    assert (
        resolve_validation_n_slab_deposit("surface_cluster", surface_config=cfg) is None
    )

    seen_n_slab: list[int] = []
    seen_ase_n_slab: list[int] = []
    real_ase = ga_mod.AseBatchRelaxer

    def _spy_ase_relaxer(*args: Any, **kwargs: Any) -> Any:
        seen_ase_n_slab.append(int(kwargs["n_slab"]))
        return real_ase(*args, **kwargs)

    class _StopAfterConfig(RuntimeError):
        pass

    def _spy_cfg(*args: Any, **kwargs: Any) -> Any:
        seen_n_slab.append(int(kwargs["n_slab"]))
        raise _StopAfterConfig()

    monkeypatch.setattr(ga_mod, "AseBatchRelaxer", _spy_ase_relaxer)
    monkeypatch.setattr(ga_mod, "_configured_relaxer", _spy_cfg)
    with pytest.raises(_StopAfterConfig):
        ga_go(
            composition=[],
            output_dir=str(tmp_path / "ga_slab_nslab"),
            calculator=EMT(),
            niter=1,
            population_size=2,
            niter_local_relaxation=1,
            system_type="surface",
            surface_config=cfg,
            verbosity=0,
            clean=True,
            rng=np.random.default_rng(0),
        )
    assert seen_ase_n_slab == [len(cfg.slab)]
    assert seen_n_slab == [len(cfg.slab)]


def test_rattle_mobile_slab_positions_handles_partial_inf_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial all-inf rows in nearest-neighbor distances must not produce NaN/inf positions."""
    from scgo.algorithms import start_generators as sg_mod

    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 2.5], [2.5, 2.5, 2.5]],
        cell=[8, 8, 12],
        pbc=[True, True, False],
    )
    # Row 0 has no neighbors > 1e-6 (all masked to inf); row 1 has finite neighbor 2.5.
    monkeypatch.setattr(
        sg_mod,
        "_pw_dist",
        lambda *_a, **_k: np.array([[0.0, 0.0, 0.0, 0.0], [2.5, 2.5, 2.5, 0.0]]),
    )
    out = sg_mod.rattle_mobile_slab_positions(
        slab, n_fixed=2, rattle_strength=0.2, rng=np.random.default_rng(0)
    )
    assert np.all(np.isfinite(out.get_positions()))


def test_update_early_stopping_ignores_non_finite_values() -> None:
    """NaN/inf fitness or raw_score must be ignored and leave state unchanged when none are finite."""
    from types import SimpleNamespace

    from scgo.algorithms.search_context import update_early_stopping_state_unified

    bad_e = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    bad_e.info["key_value_pairs"] = {
        "raw_score": float("nan"),
        "fitness": float("nan"),
    }
    good_e = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    set_tags(good_e, raw_score=5.0, fitness=2.5)

    # All non-finite -> unchanged state, no stop
    pop_nan: Any = SimpleNamespace(pop=[bad_e])
    assert update_early_stopping_state_unified(pop_nan, "low_energy", -1.0, 2, 3) == (
        -1.0,
        2,
        False,
    )
    assert update_early_stopping_state_unified(pop_nan, "high_energy", 1.0, 2, 3) == (
        1.0,
        2,
        False,
    )

    # Mixed non-finite + finite -> uses finite entry
    pop_mix: Any = SimpleNamespace(pop=[bad_e, good_e])
    assert update_early_stopping_state_unified(pop_mix, "low_energy", -1.0, 2, 3) == (
        -5.0,
        0,
        False,
    )
    assert update_early_stopping_state_unified(pop_mix, "high_energy", 1.0, 2, 3) == (
        2.5,
        0,
        False,
    )


def test_forced_mutation_only_prefers_weighted_selector_over_unary_exploration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forced_mutation_only calls draw_successful_mutation before apply_unary_exploration."""
    from types import SimpleNamespace

    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod

    sole = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    mutated_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    order: list[str] = []

    class _DummyOp:
        rng = np.random.default_rng(0)

    static_ctx = SimpleNamespace(
        system_type="gas_cluster",
        composition=["Pt", "Pt"],
        n_slab=0,
        n_frozen_prefix=0,
        use_mic=False,
        blmin={},
        fast_prefilter_enabled=False,
        freeze_core_geometry=False,
        reference_core_positions=None,
        freeze_adsorbate_internal_geometry=False,
        adsorbate_definition=None,
        adsorbate_fragment_templates=None,
        surface_config=None,
        validation=SimpleNamespace(
            target_point_group=None,
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
    )
    monkeypatch.setattr(
        ga_mod,
        "_OFFSPRING_WORKER_STATE",
        {
            "static_ctx": static_ctx,
            "operators_epoch": 1,
            "pairing": object(),
            "operators": [_DummyOp()],
            "name_map": {"fragment_reposition": 0},
            "index_to_name": {0: "fragment_reposition"},
            "mutation_weights": [1.0],
        },
    )
    monkeypatch.setattr(ga_mod, "validate_minimum_structure", lambda *_a, **_k: None)

    def _spy_draw(*_a: Any, **_k: Any) -> tuple[Atoms | None, list[str]]:
        order.append("draw")
        return mutated_atoms.copy(), ["fragment_reposition"]

    def _spy_unary(*_a: Any, **_k: Any) -> tuple[Atoms | None, list[str]]:
        order.append("unary")
        return mutated_atoms.copy(), ["rattle"]

    monkeypatch.setattr(ga_mod, "draw_successful_mutation", _spy_draw)
    monkeypatch.setattr(ga_mod, "apply_unary_exploration", _spy_unary)

    base_job = {
        "index": 0,
        "a1": sole.copy(),
        "a2": sole.copy(),
        "mobile_only": False,
        "mutation_only": True,
        "forced_mutation_only": True,
        "task_seed": 7,
        "operators_epoch": 1,
        "adaptive_config": {},
        "current_mutation_probability": 0.4,
    }
    res_forced = ga_mod._build_offspring_worker(base_job)
    assert res_forced["mutation_operator"] == "fragment_reposition"
    assert order == ["draw"]

    # Voluntary unary burst (forced_mutation_only=False) still calls unary first.
    order.clear()
    res_voluntary = ga_mod._build_offspring_worker(
        {**base_job, "forced_mutation_only": False}
    )
    assert res_voluntary["mutation_operator"] == "rattle"
    assert order == ["unary"]


def test_create_mutation_operators_wires_fragment_policy_kwargs() -> None:
    """create_mutation_operators threads fragment policy kwargs into _FragmentMutation ops."""
    from scgo.algorithms.ga_operators import create_mutation_operators
    from scgo.system_types import AdsorbateDefinition

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    ops, name_map = create_mutation_operators(
        composition=["Pt", "Pt", "Pt", "O", "H"],
        n_to_optimize=5,
        blmin={
            (78, 78): 1.5,
            (78, 8): 1.2,
            (78, 1): 1.0,
            (8, 1): 0.7,
            (8, 8): 1.0,
            (1, 1): 0.5,
        },
        rng=np.random.default_rng(0),
        system_type="surface_cluster_adsorbate",
        n_slab=4,
        adsorbate_definition=ads_def,
        allow_adsorbate_surface_detachment=True,
        enforce_adsorbate_subgraph_integrity=False,
        layer_cluster_threshold_ang=0.75,
        adsorption_height_min=1.35,
    )
    for key in ("fragment_reposition", "fragment_detach"):
        op = ops[name_map[key]]
        assert op.enforce_adsorbate_subgraph_integrity is False
        assert op.layer_cluster_threshold_ang == pytest.approx(0.75)
        assert op.adsorption_height_min == pytest.approx(1.35)


def test_update_ga_generation_metrics_filters_non_finite_diversity_scores() -> None:
    """Non-finite diversity scores on epoch refresh are ignored instead of poisoning best_value."""
    from types import SimpleNamespace

    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        _update_ga_generation_metrics,
    )
    from scgo.utils.fitness_strategies import FitnessStrategy

    bad = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    bad.info["key_value_pairs"] = {"fitness": float("nan"), "raw_score": 1.0}
    good = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
    set_tags(good, fitness=0.65, raw_score=1.0)
    pop: Any = SimpleNamespace(pop=[bad, good], _diversity_epoch=2)

    best_val, epoch, _stagn, _stop = _update_ga_generation_metrics(
        pop,
        FitnessStrategy.DIVERSITY,
        best_value=0.90,
        last_diversity_epoch=1,
        generations_without_improvement=0,
        early_stopping_niter=5,
        use_adaptive_mutations=True,
        resolved_ga_energy_tol=0.05,
        verbosity=0,
    )
    assert epoch == 2
    assert best_val is not None and np.isfinite(best_val)
    assert best_val == pytest.approx(0.65)


def test_write_relaxed_candidate_skips_bond_pairs_on_non_finite_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite relaxed positions do not call _compute_adsorbate_bond_pairs."""
    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod
    from scgo.database import close_data_connection
    from scgo.database.helpers import setup_database
    from scgo.system_types import AdsorbateDefinition, StructureValidationPolicy

    template = Atoms(
        "Pt2H2O",
        positions=[
            [0, 0, 0],
            [2.6, 0, 0],
            [1.3, -0.76, 2.0],
            [1.3, 0.76, 2.0],
            [1.3, 0.0, 2.6],
        ],
        cell=[15, 15, 15],
    )
    da = setup_database(
        output_dir=tmp_path,
        db_filename="nonfinite_pos.db",
        atoms_template=template,
        remove_existing=True,
    )
    try:
        cand = template.copy()
        da.add_unrelaxed_candidate(cand, description="mutation: rattle")
        relaxed = cand.copy()
        relaxed.positions[0, 0] = float("nan")

        called = False

        def _boom(*_a: Any, **_k: Any) -> list[tuple[int, int]]:
            nonlocal called
            called = True
            raise AssertionError("must not compute bond pairs on non-finite positions")

        monkeypatch.setattr(ga_mod, "compute_adsorbate_internal_bond_pairs", _boom)
        ads_def = AdsorbateDefinition(
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["H", "H", "O"],
            adsorbate_fragment_lengths=[3],
        )
        ctx = ga_mod._build_ga_write_context(
            n_slab=0,
            n_frozen_prefix=0,
            composition=["Pt", "Pt", "H", "H", "O"],
            adsorbate_definition=ads_def,
            system_type="gas_cluster_adsorbate",
            surface_mode=False,
            surface_config=None,
            validation=StructureValidationPolicy(),
            freeze_adsorbate_internal_geometry=True,
            freeze_core_geometry=False,
            adsorbate_fragment_templates=None,
            fitness_strategy="low_energy",
            diversity_scorer=None,
        )
        err = ga_mod._write_relaxed_candidate(
            da, cand, relaxed, energy=-5.0, ctx=ctx, generation=0
        )
        assert err == "non-finite relaxed positions"
        assert called is False
    finally:
        close_data_connection(da)


def test_build_ga_relaxer_forwards_surface_and_adsorbate_params_to_torchsim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-built TorchSimBatchRelaxer receives surface_mode, n_slab, and adsorbate_definition."""
    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod
    from scgo.system_types import AdsorbateDefinition, StructureValidationPolicy

    captured: dict[str, Any] = {}

    def _fake_build(calc: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(ga_mod, "is_ml_calculator", lambda _c: True)
    monkeypatch.setattr(ga_mod, "build_torchsim_relaxer", _fake_build)
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    ga_mod._build_ga_relaxer(
        calculator=object(),
        optimizer=ga_mod.FIRE,
        relaxer=None,
        torchsim_dtype=None,
        torchsim_params=None,
        fmax=0.05,
        max_steps=10,
        expected_max_atoms=12,
        surface_mode=True,
        n_slab=9,
        exact_pg=None,
        validation=StructureValidationPolicy(),
        adsorbate_definition=ads_def,
        freeze_core_geometry=False,
    )
    assert captured["torchsim_params"] == {
        "surface_mode": True,
        "n_slab": 9,
        "adsorbate_definition": ads_def,
    }


def test_ga_adaptive_retry_params_registered_validated_and_exercised(
    tmp_path: Path,
) -> None:
    """Adaptive retry params are accepted by validate_algorithm_params and validated in ga_go."""
    from scgo.exceptions import SCGOValidationError
    from scgo.utils.run_helpers import validate_algorithm_params

    validate_algorithm_params(
        {
            "ga_adaptive_retry_enabled": True,
            "ga_retry_floor_multiplier": 2,
            "ga_retry_ceiling_multiplier": 6,
        },
        "ga",
    )
    with pytest.raises(SCGOValidationError, match="ga_retry_floor_multiplier"):
        ga_go(
            ["Pt"] * 3,
            system_type="gas_cluster",
            calculator=EMT(),
            niter=1,
            population_size=3,
            niter_local_relaxation=1,
            output_dir=str(tmp_path / "bad_floor"),
            rng=np.random.default_rng(1),
            verbosity=0,
            ga_retry_floor_multiplier=0,
        )
    with pytest.raises(SCGOValidationError, match="ga_retry_ceiling_multiplier"):
        ga_go(
            ["Pt"] * 3,
            system_type="gas_cluster",
            calculator=EMT(),
            niter=1,
            population_size=3,
            niter_local_relaxation=1,
            output_dir=str(tmp_path / "bad_ceil"),
            rng=np.random.default_rng(1),
            verbosity=0,
            ga_retry_floor_multiplier=5,
            ga_retry_ceiling_multiplier=3,
        )


def test_ga_go_diversity_strategy_constructs_fitness_strategy_population_and_refreshes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real ga_go(fitness_strategy='diversity') constructs FitnessStrategyPopulation and fires epoch refresh."""
    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod
    from scgo.ase_ga_patches.population import FitnessStrategyPopulation
    from tests.helpers import write_minima_db

    ref_db = write_minima_db(
        tmp_path / "refs" / "run_001" / "ga_go.db",
        [
            (
                Atoms(
                    "Pt4",
                    positions=[
                        [0.0, 0.0, 0.0],
                        [2.5, 0.0, 0.0],
                        [1.25, 2.16, 0.0],
                        [1.25, 0.72, 2.04],
                    ],
                ),
                -10.0,
            )
        ],
        run_id="run_001",
    )

    created_pops: list[FitnessStrategyPopulation] = []

    class _SpyFitnessPop(FitnessStrategyPopulation):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_pops.append(self)

    monkeypatch.setattr(ga_mod, "FitnessStrategyPopulation", _SpyFitnessPop)

    minima = ga_go(
        ["Pt"] * 4,
        system_type="gas_cluster",
        calculator=EMT(),
        relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
        niter=2,
        population_size=4,
        offspring_fraction=0.5,
        niter_local_relaxation=1,
        fitness_strategy="diversity",
        diversity_reference_db=str(ref_db),
        diversity_update_interval=1,
        output_dir=str(tmp_path / "div_ga"),
        rng=np.random.default_rng(42),
        verbosity=0,
    )
    assert len(minima) > 0
    assert len(created_pops) == 1
    assert isinstance(created_pops[0], FitnessStrategyPopulation)
    assert created_pops[0]._diversity_epoch >= 1


def test_ga_wave_builder_resets_drawn_pairs_cycle_on_small_population() -> None:
    """Exhausting unique pairs on a small population resets drawn_pairs without parents_exhausted."""
    from types import SimpleNamespace

    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod
    from scgo.ase_ga_patches.population import Population
    from scgo.system_types import StructureValidationPolicy

    members = []
    for cid, e in ((1, -3.0), (2, -2.5), (3, -2.0)):
        at = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        at.info["confid"] = cid
        at.info["key_value_pairs"] = {"raw_score": -e}
        members.append(at)

    class _FakeDC:
        def get_all_relaxed_candidates(self, **_kw: Any) -> list[Atoms]:
            return list(members)

        def get_participation_in_pairing(
            self,
        ) -> tuple[dict[Any, Any], set[tuple[int, int]]]:
            return ({}, set())

    pop = Population(
        data_connection=_FakeDC(),  # type: ignore[arg-type]
        population_size=3,
        comparator=SimpleNamespace(looks_like=lambda _a, _b: False),
        ga_eligible_default=True,
        rng=np.random.default_rng(11),
    )
    pop.update(new_cand=[])
    state = ga_mod._OffspringWaveState(
        max_attempts=20, n_offspring=6, max_parent_selection_misses=6
    )
    ctx = ga_mod.OffspringBuildContext(
        atoms_template=members[0],
        n_to_optimize=2,
        composition=["Pt", "Pt"],
        blmin={},
        system_type="gas_cluster",
        n_slab=0,
        n_frozen_prefix=0,
        use_mic=False,
        slab_for_pairing=None,
        surface_normal_axis=2,
        adsorbate_definition=None,
        validation=StructureValidationPolicy(),
        freeze_adsorbate_internal_geometry=False,
        adsorbate_fragment_templates=None,
        surface_config=None,
        operators_list=[],
        name_map={},
        fast_prefilter_enabled=False,
        freeze_core_geometry=False,
        reference_core_positions=None,
    )
    jobs = ga_mod._build_offspring_jobs_for_wave(
        population=pop,
        state=state,
        offspring_ctx=ctx,
        jobs_target=5,
        adaptive_config={},
        current_mutation_probability=0.5,
        rng=np.random.default_rng(12),
        generation=1,
    )
    assert len(jobs) == 5
    assert state.parents_exhausted is False
