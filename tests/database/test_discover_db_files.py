"""Tests for consolidated database discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ase import Atoms

from scgo.database.discovery import _filter_by_composition, discover_db_files
from scgo.database.registry import get_registry
from scgo.exceptions import SCGOValidationError
from tests.database.conftest import touch_scgo_db as _touch_scgo_db
from tests.helpers import write_minima_db


def _create_relaxed_scgo_db(
    run_dir: Path, symbols: str, filename: str = "ga_go.db"
) -> Path:
    atoms = Atoms(
        symbols,
        positions=[[i * 2.5, 0.0, 0.0] for i in range(len(Atoms(symbols)))],
    )
    return write_minima_db(run_dir / filename, [(atoms, 1.0)])


def test_nested_db_under_run_is_discovered(tmp_path):
    nested = tmp_path / "run_0001" / "subdir" / "ga_go.db"
    _touch_scgo_db(nested)
    via_helper = discover_db_files(
        tmp_path,
        db_filename="*.db",
        merge_registry=False,
        require_scgo=True,
        nested_under_run=True,
    )
    via_registry = discover_db_files(
        tmp_path,
        db_filename="*.db",
        merge_registry=True,
        require_scgo=True,
        nested_under_run=True,
    )
    resolved = nested.resolve()
    assert resolved in {p.resolve() for p in via_helper}
    assert resolved in {p.resolve() for p in via_registry}


def test_path_filter_applies_to_registry_and_glob_hits(tmp_path):
    kept = tmp_path / "run_keep" / "ga_go.db"
    dropped = tmp_path / "run_drop" / "ga_go.db"
    _touch_scgo_db(kept)
    _touch_scgo_db(dropped)

    reg = get_registry(tmp_path)
    reg.clear()
    reg.register_database(kept, run_id="run_keep")
    reg.register_database(dropped, run_id="run_drop")

    found = discover_db_files(
        tmp_path,
        merge_registry=True,
        require_scgo=True,
        path_filter=lambda p: "run_drop" not in str(p),
    )
    resolved = {p.resolve() for p in found}
    assert kept.resolve() in resolved
    assert dropped.resolve() not in resolved


def test_discover_db_files_applies_default_composition_filter(tmp_path):
    pt2_db = _create_relaxed_scgo_db(tmp_path / "run_pt2", "Pt2")
    au2_db = _create_relaxed_scgo_db(tmp_path / "run_au2", "Au2")

    found = discover_db_files(
        tmp_path,
        composition=["Pt", "Pt"],
        merge_registry=False,
        require_scgo=True,
    )
    resolved = {p.resolve() for p in found}
    assert pt2_db.resolve() in resolved
    assert au2_db.resolve() not in resolved


@pytest.mark.parametrize("bad_value", ["../escape", "a/b", r"a\b", "..", "."])
def test_discover_db_files_rejects_traversal_in_run_id_and_filename(
    tmp_path, bad_value
):
    with pytest.raises(SCGOValidationError, match="run_id"):
        discover_db_files(tmp_path, run_id=bad_value)

    with pytest.raises(SCGOValidationError, match="db_filename"):
        discover_db_files(tmp_path, db_filename=bad_value)


def test_discover_db_files_handles_glob_metachars_and_containment_and_dirs(tmp_path):
    # Base dir with glob brackets must be escaped cleanly.
    bracket_root = tmp_path / "work[1]"
    inside_db = bracket_root / "run_001" / "ga_go.db"
    _touch_scgo_db(inside_db)

    # A directory matching *.db must be ignored (is_file() check).
    fake_dir = bracket_root / "run_001" / "fake.db"
    fake_dir.mkdir(parents=True)

    # A database outside bracket_root must not be returned via a relative .. pattern.
    outside_db = tmp_path / "outside.db"
    _touch_scgo_db(outside_db)

    found = discover_db_files(
        bracket_root,
        merge_registry=False,
        require_scgo=True,
    )
    assert {p.resolve() for p in found} == {inside_db.resolve()}

    escaped = discover_db_files(
        bracket_root,
        pattern="../*.db",
        merge_registry=False,
        require_scgo=False,
    )
    assert escaped == []


def test_discovery_falls_back_on_corrupt_metadata_and_surface_slab_formula(tmp_path):
    # 1. Corrupt metadata.json (missing required path_key) falls back to DB probe.
    corrupt_run = tmp_path / "run_corrupt"
    corrupt_db = _create_relaxed_scgo_db(corrupt_run, "Pt2")
    (corrupt_run / "metadata.json").write_text(
        json.dumps({"run_id": "run_corrupt"}), encoding="utf-8"
    )

    # 2. Surface slab run has mobile-only formula "Pt2" but path_key "Pt2_on_Cu4"
    # and actual DB atoms Cu4Pt2 -> must NOT short-circuit and match gas Pt2.
    slab_run = tmp_path / "run_slab"
    slab_db = _create_relaxed_scgo_db(slab_run, "Cu4Pt2")
    (slab_run / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": "run_slab",
                "path_key": "Pt2_on_Cu4",
                "formula": "Pt2",
                "composition": ["Pt", "Pt"],
            }
        ),
        encoding="utf-8",
    )

    get_registry(tmp_path).clear()
    found_pt2 = discover_db_files(
        tmp_path,
        composition=["Pt", "Pt"],
        merge_registry=True,
        require_scgo=True,
        nested_under_run=True,
    )
    resolved_pt2 = {p.resolve() for p in found_pt2}
    assert corrupt_db.resolve() in resolved_pt2
    assert slab_db.resolve() not in resolved_pt2


def test_discover_db_files_applies_explicit_composition_filter_to_registry_entries(
    tmp_path,
) -> None:
    """Explicit composition_filter must also filter registry hits when merge_registry=True."""
    kept = _create_relaxed_scgo_db(tmp_path / "run_keep", "Pt2")
    dropped = _create_relaxed_scgo_db(tmp_path / "run_drop", "Pt2")
    unregistered_kept = _create_relaxed_scgo_db(tmp_path / "run_unreg_keep", "Pt2")

    reg = get_registry(tmp_path)
    reg.clear()
    reg.register_database(kept, composition=["Pt", "Pt"], run_id="run_keep")
    reg.register_database(dropped, composition=["Pt", "Pt"], run_id="run_drop")

    filter_seen: list[Path] = []

    def _custom_comp_filter(files: list[Path], comp: list[str]) -> list[Path]:
        assert comp == ["Pt", "Pt"]
        filter_seen.extend(files)
        return [p for p in files if "drop" not in str(p)]

    found = discover_db_files(
        tmp_path,
        composition=["Pt", "Pt"],
        merge_registry=True,
        require_scgo=True,
        composition_filter=_custom_comp_filter,
    )
    resolved = {p.resolve() for p in found}
    assert resolved == {kept.resolve(), unregistered_kept.resolve()}
    assert dropped.resolve() in {p.resolve() for p in filter_seen}


def test_discover_db_files_allows_double_dots_within_safe_basename(tmp_path):
    """Safe single basenames containing '..' (like 'a..b.db') are valid."""
    dotted = tmp_path / "run_001" / "a..b.db"
    _touch_scgo_db(dotted)
    found = discover_db_files(
        tmp_path,
        db_filename="a..b.db",
        merge_registry=False,
        require_scgo=True,
    )
    assert [p.resolve() for p in found] == [dotted.resolve()]


def test_discover_db_files_matches_registry_with_fnmatch_filename(tmp_path):
    """Registry hits are filtered via fnmatch when db_filename != '*.db'."""
    ga_db = tmp_path / "custom_dir" / "ga_go.db"
    bh_db = tmp_path / "custom_dir" / "bh_go.db"
    _touch_scgo_db(ga_db)
    _touch_scgo_db(bh_db)

    reg = get_registry(tmp_path)
    reg.clear()
    reg.register_database(ga_db, run_id="run_001")
    reg.register_database(bh_db, run_id="run_001")

    found_ga = discover_db_files(
        tmp_path,
        db_filename="ga_go.db",
        merge_registry=True,
        require_scgo=True,
    )
    assert [p.resolve() for p in found_ga] == [ga_db.resolve()]

    found_glob = discover_db_files(
        tmp_path,
        db_filename="*_go.db",
        merge_registry=True,
        require_scgo=True,
    )
    assert {p.resolve() for p in found_glob} == {ga_db.resolve(), bh_db.resolve()}


def test_filter_by_composition_handles_missing_and_non_sqlite_files(
    tmp_path: Path,
) -> None:
    """Read-only composition probe skips missing and non-SQLite files gracefully."""
    valid = _create_relaxed_scgo_db(tmp_path / "run_ok", "Pt2")
    missing = tmp_path / "run_missing" / "ga_go.db"
    corrupt = tmp_path / "run_corrupt" / "ga_go.db"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a sqlite database")

    kept = _filter_by_composition(tmp_path, [valid, missing, corrupt], ["Pt", "Pt"])
    assert [p.resolve() for p in kept] == [valid.resolve()]
