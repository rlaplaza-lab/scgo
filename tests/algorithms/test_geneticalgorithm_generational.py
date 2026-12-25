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

    unique_confids = {a.info.get("confid") for a in gen0}
    assert len(unique_confids) - population_size == expected_offspring


def test_ga_go_parallel_offspring_deterministic(tmp_path: Path) -> None:
    calc = EMT()
    kwargs: dict[str, Any] = {
        "composition": ["Pt"] * 3,
        "calculator": calc,
        "relaxer": MockRelaxer(max_steps=1),
        "niter": 1,
        "population_size": 3,
        "offspring_fraction": 0.34,
        "niter_local_relaxation": 1,
        "batch_size": None,
        "verbosity": 0,
        "clean": True,
        "previous_search_glob": ".__scgo_no_prior_runs__/**/*.db",
    }
    assert_serial_parallel_offspring_equal(
        tmp_path,
        seed=1234,
        ga_kwargs=kwargs,
        rtol=0.0,
        atol=1e-12,
        output_suffix_serial="torchsim_single_worker",
        output_suffix_parallel="torchsim_parallel_worker",
    )


@pytest.mark.requires_multicore
@pytest.mark.xdist_group(name="no_nested_pool")
def test_ga_go_parallel_offspring_deterministic_adaptive_pt4(tmp_path: Path) -> None:
    calc = EMT()
    kwargs: dict[str, Any] = {
        "composition": ["Pt"] * 4,
        "calculator": calc,
        "relaxer": MockRelaxer(max_steps=1),
        "niter": 1,
        "population_size": 4,
        "offspring_fraction": 0.5,
        "niter_local_relaxation": 2,
        "batch_size": None,
        "verbosity": 0,
        "use_adaptive_mutations": True,
        "clean": True,
        "previous_search_glob": ".__scgo_no_prior_runs__/**/*.db",
    }
    assert_serial_parallel_offspring_equal(
        tmp_path,
        seed=271828,
        ga_kwargs=kwargs,
        rtol=0.0,
        atol=1e-12,
        output_suffix_serial="adaptive_single_worker",
        output_suffix_parallel="adaptive_parallel_worker",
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
    from ase.calculators.emt import EMT
    from ase_ga.utilities import closest_distances_generator, get_all_atom_types

    from scgo.algorithms.ga_operators import create_mutation_operators
    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        OffspringBuildContext,
        _picklable_atoms_copy,
    )
    from scgo.system_types import StructureValidationPolicy
    from scgo.utils.mutation_weights import get_adaptive_mutation_config

    composition = ["Pt", "Pt", "Pt"]
    atoms_template = Atoms(
        symbols=composition,
        positions=[[0, 0, 0]] * 3,
        cell=[10, 10, 10],
        pbc=False,
    )
    atoms_template.calc = EMT()
    all_atom_types = get_all_atom_types(atoms_template, [78])
    blmin = closest_distances_generator(all_atom_types, ratio_of_covalent_radii=0.7)
    operators_list, name_map = create_mutation_operators(
        composition=composition,
        n_to_optimize=3,
        blmin=blmin,
        rng=rng,
    )
    adaptive_config = get_adaptive_mutation_config(
        composition=composition,
        current_generation=0,
        total_generations=1,
        use_adaptive=True,
        generations_without_improvement=0,
    )
    ctx = OffspringBuildContext(
        atoms_template=_picklable_atoms_copy(atoms_template),
        n_to_optimize=3,
        composition=composition,
        blmin=blmin,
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
        adaptive_config=adaptive_config,
        current_mutation_probability=0.3,
        operators_list=operators_list,
        name_map=name_map,
        operators_epoch=0,
    )
    unpickled = pickle.loads(pickle.dumps(ctx))
    assert unpickled.n_to_optimize == 3
    assert unpickled.composition == composition
    assert unpickled.blmin == blmin
    assert unpickled.system_type == "gas_cluster"
    assert unpickled.current_mutation_probability == pytest.approx(0.3)
    assert unpickled.name_map == name_map
    assert len(unpickled.operators_list) == len(operators_list)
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


def test_per_gen_max_targets_population_when_batch_size_none(
    tmp_path: Path, rng: Generator
) -> None:
    """batch_size=None relaxes all generation offspring in one batch; explicit batch_size caps each call."""
    _ = rng

    class _BatchSizeRecorder:
        def __init__(self, max_steps: int = 1) -> None:
            self.max_steps = max_steps
            self.batch_sizes: list[int] = []

        def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
            self.batch_sizes.append(len(batch))
            return [(-1.0 - 0.01 * i, a.copy()) for i, a in enumerate(batch)]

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

    class _ChunkRecorder:
        def __init__(self) -> None:
            self.max_steps = 1
            self.batch_sizes: list[int] = []

        def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
            self.batch_sizes.append(len(batch))
            return [(-1.0 - 0.01 * i, a.copy()) for i, a in enumerate(batch)]

    recorder = _ChunkRecorder()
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
    from ase_ga.utilities import closest_distances_generator, get_all_atom_types

    from scgo.algorithms.ga_operators import create_mutation_operators
    from scgo.utils.mutation_weights import get_adaptive_mutation_config

    comp = ["Pt", "Pt", "Pt"]
    tmpl = Atoms(
        comp, positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]], cell=[15] * 3
    )
    blmin = closest_distances_generator(get_all_atom_types(tmpl, [78]), 0.7)
    ops, name_map = create_mutation_operators(
        comp, 3, blmin, rng=np.random.default_rng(0)
    )
    adaptive0 = get_adaptive_mutation_config(
        composition=comp, current_generation=0, total_generations=10, use_adaptive=True
    )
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
    ctx = ga_mod.OffspringBuildContext(
        atoms_template=tmpl.copy(),
        n_to_optimize=3,
        composition=comp,
        blmin=blmin,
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
        adaptive_config=adaptive0,
        current_mutation_probability=0.0,
        operators_list=ops,
        name_map=name_map,
        operators_epoch=0,
        fast_prefilter_enabled=True,
    )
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
    assert "--- Generation 0 ---" in captured_v1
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
    assert "--- Generation 0 ---" in captured_v2
    assert "Crossover:" in captured_v2
    assert "Offspring 1:" in captured_v2 or "Offspring 2:" in captured_v2
    assert "Generation 0 offspring loop: n_offspring=" not in captured_v2
    assert "Offspring rejected by system_type validation" not in captured_v2


def test_read_candidate_batch_excludes_relaxed_gaid_and_respects_to_take(
    tmp_path: Path,
) -> None:
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "candidates.db"
    prep = create_preparedb(pt2, db_path, population_size=4)
    for i in range(2):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(i + 1))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")

    da = DataConnection(str(db_path))
    assert len(_read_candidate_batch(da, to_take=1)) == 1
    batch = _read_candidate_batch(da, to_take=10)
    assert len(batch) == 2
    gaid = int(batch[0].info["confid"])

    relaxed = pt2.copy()
    relaxed.info["confid"] = gaid
    relaxed.info.setdefault("key_value_pairs", {})
    relaxed.info.setdefault("data", {})
    relaxed.calc = EMT()
    energy = float(relaxed.get_potential_energy())
    relaxed.calc = SinglePointCalculator(relaxed, energy=energy)
    set_tags(relaxed, raw_score=-energy)
    da.add_relaxed_step(relaxed)

    assert list(da.c.select(relaxed=0, gaid=gaid))
    remaining = _read_candidate_batch(da, to_take=10)
    assert len(remaining) == 1
    assert int(remaining[0].info["confid"]) != gaid


def test_read_candidate_batch_none_returns_all_pending(tmp_path: Path) -> None:
    """to_take=None returns every unrelaxed gaid without capping."""
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "all_pending.db"
    prep = create_preparedb(pt2, db_path, population_size=10)
    for i in range(5):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(i + 1))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")

    da = DataConnection(str(db_path))
    batch = _read_candidate_batch(da, to_take=None)
    assert len(batch) == 5


def test_read_candidate_batch_uses_metadata_only_selects(tmp_path: Path) -> None:
    """The exclusion selects for relaxed/queued/pending use include_data=False."""
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "meta.db"
    prep = create_preparedb(pt2, db_path, population_size=4)
    for i in range(2):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(i + 1))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")

    da = DataConnection(str(db_path))

    original_select = da.c.select
    exclusion_select_kwargs: list[dict[str, Any]] = []

    def _spy_select(*args: Any, **kwargs: Any) -> Any:
        if ("relaxed" in kwargs or "queued" in kwargs) and "gaid" not in kwargs:
            exclusion_select_kwargs.append(kwargs)
        return original_select(*args, **kwargs)

    with patch.object(da.c, "select", side_effect=_spy_select):
        _read_candidate_batch(da, to_take=10)

    assert len(exclusion_select_kwargs) == 3, (
        f"Expected 3 exclusion selects, got {len(exclusion_select_kwargs)}"
    )
    for kw in exclusion_select_kwargs:
        assert kw.get("include_data") is False, (
            f"Exclusion select called with include_data={kw.get('include_data')} — "
            "expected False for metadata-only reads"
        )


def test_read_candidate_batch_order_sorted_by_gaid(tmp_path: Path) -> None:
    """Returned candidates are sorted by gaid regardless of insertion order."""
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "order.db"
    prep = create_preparedb(pt2, db_path, population_size=10)
    for i in range(4):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(4 - i))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")

    da = DataConnection(str(db_path))
    batch = _read_candidate_batch(da, to_take=None)
    confids = [int(a.info["confid"]) for a in batch]
    assert confids == sorted(confids), "batch must be sorted by gaid"


def test_read_candidate_batch_excludes_many_relaxed_gaids(tmp_path: Path) -> None:
    """With many already-relaxed gaids, only genuinely pending ones are returned."""
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "many_relaxed.db"
    prep = create_preparedb(pt2, db_path, population_size=20)
    for i in range(8):
        cand = pt2.copy()
        set_tags(cand, raw_score=-float(i + 1))
        prep.add_unrelaxed_candidate(cand, description=f"cand:{i}")

    da = DataConnection(str(db_path))
    all_unrelaxed = _read_candidate_batch(da, to_take=None)
    assert len(all_unrelaxed) == 8
    for cand in all_unrelaxed[:6]:
        gaid = int(cand.info["confid"])
        rel = pt2.copy()
        rel.info["confid"] = gaid
        rel.info["key_value_pairs"] = {"raw_score": -1.0}
        rel.info["data"] = {}
        rel.calc = SinglePointCalculator(rel, energy=-1.0)
        da.add_relaxed_step(rel)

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


def test_build_offspring_jobs_falls_back_to_unary_mutation_for_single_member_pop() -> (
    None
):
    """A 1-member GA population must emit mutation_only jobs instead of deadlocking."""
    from types import SimpleNamespace
    from typing import cast

    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        _build_offspring_jobs_for_wave,
        _OffspringWaveState,
    )

    sole = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pop = SimpleNamespace(pop=[sole], get_two_candidates=lambda: None)
    offspring_ctx = SimpleNamespace(
        system_type="surface",
        n_slab=0,
        n_frozen_prefix=0,
        adsorbate_definition=None,
        validation=SimpleNamespace(
            target_point_group=None,
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
        adaptive_config={"unary_offspring_fraction": 0.0},
        operators_epoch=0,
        current_mutation_probability=0.4,
    )
    state = _OffspringWaveState()
    jobs = _build_offspring_jobs_for_wave(
        jobs_target=3,
        population=cast(Any, pop),
        offspring_ctx=cast(Any, offspring_ctx),
        rng=np.random.default_rng(0),
        generation=0,
        state=state,
    )
    assert len(jobs) == 3
    assert all(job["mutation_only"] is True for job in jobs)
    assert all(job["forced_mutation_only"] is True for job in jobs)
    assert state.parents_exhausted is False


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
