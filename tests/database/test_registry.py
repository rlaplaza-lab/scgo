from pathlib import Path

from ase.db import connect

from scgo.database.registry import get_registry


def test_database_registry_register_find_and_clear(tmp_path, single_atom):
    base = tmp_path
    dbpath = base / "some_dir" / "my.db"
    dbpath.parent.mkdir(parents=True)

    # Create simple ASE DB
    db = connect(str(dbpath))
    db.write(single_atom.copy(), relaxed=True)

    reg = get_registry(base)
    reg.clear()

    # Register DB with explicit metadata
    reg.register_database(dbpath, composition=["Pt"], run_id="run_xyz")

    # find_databases should locate the registered DB
    found = reg.find_databases(run_id="run_xyz")
    assert len(found) == 1
    assert Path(found[0]).resolve() == dbpath.resolve()

    # Unfiltered find_databases should include it
    all_db = reg.find_databases()
    assert any(Path(p).resolve() == dbpath.resolve() for p in all_db)

    # clear removes all entries
    reg.clear()
    assert reg.find_databases(run_id="run_xyz") == []


def test_setup_database_registers_registry(tmp_path, pt2_atoms):
    from scgo.database import close_data_connection
    from scgo.database.helpers import setup_database

    reg = get_registry(tmp_path)
    reg.clear()

    # Create DB via setup_database (should auto-register)
    da = setup_database(
        tmp_path, "auto_register.db", pt2_atoms, initial_candidate=pt2_atoms
    )
    try:
        db_path = tmp_path / "auto_register.db"

        entries = reg.find_databases()
        assert any(Path(p).resolve() == db_path.resolve() for p in entries)
    finally:
        close_data_connection(da)


def test_setup_database_registers_search_level_registry(tmp_path):
    """DB under run_*/ inside *_searches is registered only at the search root."""

    from scgo.database import close_data_connection
    from scgo.database.helpers import setup_database

    # Build canonical run layout under a search directory
    search_dir = tmp_path / "Pt6_searches"
    run_dir = search_dir / "run_000"
    run_dir.mkdir(parents=True)

    get_registry(run_dir).clear()
    get_registry(search_dir).clear()

    # Create DB in the run directory (this is what the optimizer does)
    from tests.helpers import create_test_atoms

    pt6 = create_test_atoms(["Pt"] * 6)
    da = setup_database(str(run_dir), "ga_go.db", pt6, initial_candidate=pt6)
    try:
        db_path = run_dir / "ga_go.db"

        # No per-trial registry file when under *_searches
        trial_entries = get_registry(run_dir).find_databases()
        assert trial_entries == []

        search_reg = get_registry(search_dir)
        search_entries = search_reg.find_databases()
        assert any(Path(p).resolve() == db_path.resolve() for p in search_entries)
    finally:
        close_data_connection(da)


def test_create_preparedb_registers_registry(tmp_path, pt2_atoms):
    from tests.helpers import create_preparedb

    reg = get_registry(tmp_path)
    reg.clear()

    # Create DB via PrepareDB helper (test utility)
    create_preparedb(pt2_atoms, tmp_path / "prepared.db", population_size=5)
    db_path = tmp_path / "prepared.db"

    entries = reg.find_databases()
    assert any(Path(p).resolve() == db_path.resolve() for p in entries)


def test_register_database_best_effort_handles_bad_atoms_template(tmp_path):
    """_register_database_best_effort tolerates a bad atoms_template (composition may be None)."""
    from scgo.database.helpers import _register_database_best_effort

    reg = get_registry(tmp_path)
    reg.clear()

    # Create trial directory and db file path under base
    trial_dir = tmp_path / "run_1"
    trial_dir.mkdir(parents=True)
    db_path = trial_dir / "ga_go.db"

    # atoms_template stub that raises when asked for chemical symbols
    class BadAtomsTemplate:
        def get_chemical_symbols(self):
            raise AttributeError("simulated - missing internals")

        def get_atomic_numbers(self):
            return [78, 78]

    # Call the best-effort registration helper — should not raise
    _register_database_best_effort(
        str(trial_dir), str(db_path), BadAtomsTemplate(), "run_1"
    )

    # ``find_databases`` only returns entries whose file still exists on disk,
    # so create the (empty) db file that the registration recorded.
    db_path.touch()

    # Under the unified registry root policy, a run_* trial dir registers into
    # its parent output directory so discover_db_files(tmp_path) gets a hit.
    base_entries = reg.find_databases()
    assert any(Path(p).resolve() == db_path.resolve() for p in base_entries)


def test_registry_eviction_and_clear(tmp_path):
    """The global registry cache is bounded and can be cleared."""
    from scgo.database.constants import DEFAULT_REGISTRY_MAX_SIZE
    from scgo.database.registry import (
        _global_registries,
        clear_registry,
        get_registry,
    )

    clear_registry()
    assert len(_global_registries) == 0

    # Pin the first registry instance; it must be evicted once the cap is exceeded.
    first = get_registry(tmp_path / "oldest")
    kept = [get_registry(tmp_path / f"d{i}") for i in range(DEFAULT_REGISTRY_MAX_SIZE)]

    # Cache stays bounded by the cap.
    assert len(_global_registries) == DEFAULT_REGISTRY_MAX_SIZE

    # Recently-used entries remain cached (exact same instance returned).
    assert get_registry(tmp_path / f"d{DEFAULT_REGISTRY_MAX_SIZE - 1}") is kept[-1]
    assert get_registry(tmp_path / "d1") is kept[1]

    # Oldest entry was evicted; a fresh instance is now returned for it.
    assert get_registry(tmp_path / "oldest") is not first

    clear_registry()
    assert len(_global_registries) == 0


def test_registry_thread_safety(tmp_path):
    """Concurrent register_database and find_databases calls do not race."""
    from concurrent.futures import ThreadPoolExecutor

    reg = get_registry(tmp_path)
    reg.clear()

    db_paths = []
    for i in range(20):
        p = tmp_path / f"run_{i:03d}" / "ga_go.db"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        db_paths.append(p)

    def _writer(idx: int) -> None:
        reg.register_database(
            db_paths[idx], composition=["Pt", "Pt"], run_id=f"run_{idx:03d}"
        )

    def _reader() -> int:
        return len(reg.find_databases(composition=["Pt", "Pt"]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_writer, i) for i in range(len(db_paths))]
        futs.extend(pool.submit(_reader) for _ in range(20))
        for fut in futs:
            fut.result()

    assert len(reg.find_databases(composition=["Pt", "Pt"])) == len(db_paths)


def test_setup_database_context_manager(tmp_path, pt2_atoms):
    from scgo.database.connection import get_connection
    from scgo.database.helpers import setup_database

    # Use context-manager returned by setup_database
    with setup_database(
        tmp_path, "cm.db", pt2_atoms, initial_candidate=pt2_atoms
    ) as da:
        from tests.helpers import create_test_atoms

        a = create_test_atoms(["Pt", "Pt"], positions=[[0, 0, 0], [1.5, 0, 0]])
        # Insert as unrelaxed first so ASE assigns confid/identifiers as expected
        a.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5
        da.add_unrelaxed_candidate(a, description="cm:test")

        # Retrieve the unrelaxed candidate and promote to relaxed state
        u = da.get_an_unrelaxed_candidate()
        assert u is not None
        u.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5
        da.add_relaxed_step(u)
        assert len(da.get_all_relaxed_candidates()) == 1

    # After exiting the context, DB should be readable and contain the relaxed row
    with get_connection(tmp_path / "cm.db") as da2:
        assert len(da2.get_all_relaxed_candidates()) == 1


def test_registry_root_non_searches_dir_and_bounded_ref_memory(
    tmp_path: Path,
) -> None:
    """Registry hits work outside *_searches dirs; max_structures caps rows without raw_score."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.database.connection import close_data_connection
    from scgo.database.discovery import discover_db_files
    from scgo.database.helpers import load_reference_structures, setup_database
    from scgo.database.registry import clear_registry

    clear_registry()
    try:
        run_dir = tmp_path / "run_001"
        run_dir.mkdir()
        tmpl = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        da = setup_database(
            run_dir, "ga_go.db", tmpl, initial_candidate=tmpl, run_id="run_001"
        )
        close_data_connection(da)
        db_file = run_dir / "ga_go.db"
        # Insert 10 final rows without raw_score (energy column only).
        with connect(str(db_file)) as db:
            for idx in range(10):
                a = tmpl.copy()
                a.positions[1, 0] += 0.01 * idx
                a.calc = SinglePointCalculator(a, energy=-10.0 - idx)
                db.write(a, relaxed=True, final_unique_minimum=True)

        found = discover_db_files(tmp_path, merge_registry=True)
        assert any(p.resolve() == db_file.resolve() for p in found)

        refs = load_reference_structures(
            "run_*/*.db",
            composition=["Pt", "Pt"],
            max_structures=3,
            base_dir=tmp_path,
        )
        assert len(refs) == 3
    finally:
        clear_registry()
