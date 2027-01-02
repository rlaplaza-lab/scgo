"""Tests for transition-state network metadata and statistics helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from scgo.ts_search.neb_finalize import compute_ts_statistics
from scgo.ts_search.ts_network import save_ts_network_metadata


@pytest.fixture
def sample_ts_results() -> list[dict[str, Any]]:
    """Create sample TS results for testing."""
    return [
        {
            "pair_id": "0_1",
            "status": "success",
            "reactant_energy": -5.0,
            "product_energy": -4.8,
            "ts_energy": -4.5,
            "barrier_height": 0.5,
            "barrier_forward": 0.5,
            "barrier_reverse": 0.3,
            "neb_converged": True,
            "n_images": 5,
        },
        {
            "pair_id": "1_2",
            "status": "success",
            "reactant_energy": -4.8,
            "product_energy": -4.6,
            "ts_energy": -4.3,
            "barrier_height": 0.5,
            "barrier_forward": 0.5,
            "barrier_reverse": 0.7,
            "neb_converged": True,
            "n_images": 5,
        },
        {
            "pair_id": "0_2",
            "status": "success",
            "reactant_energy": -5.0,
            "product_energy": -4.6,
            "ts_energy": -4.2,
            "barrier_height": 0.8,
            "barrier_forward": 0.8,
            "barrier_reverse": 1.4,
            "neb_converged": False,
            "n_images": 5,
        },
        {
            "pair_id": "2_3",
            "status": "failed",
            "error": "NEB did not converge",
        },
    ]


def test_save_ts_network_metadata(
    sample_ts_results: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Test saving TS network metadata and aggregate barrier statistics."""
    output_path = save_ts_network_metadata(
        sample_ts_results,
        str(tmp_path),
        composition=["Cu", "Cu", "Cu"],
        minima_count=4,
    )

    assert os.path.exists(output_path)
    assert "ts_network_metadata.json" in output_path

    with open(output_path, encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["formula"] == "Cu3"
    assert metadata["num_minima"] == 4
    assert len(metadata["ts_connections"]) == 3  # Only successful ones
    stats = metadata["statistics"]
    assert stats["total_ts_found"] == 3
    assert stats["successful_ts"] == 3
    assert stats["converged_ts"] == 2
    assert stats["min_barrier"] == pytest.approx(0.5, rel=1e-6)
    assert stats["max_barrier"] == pytest.approx(0.8, rel=1e-6)
    assert stats["avg_barrier"] == pytest.approx((0.5 + 0.5 + 0.8) / 3, rel=1e-6)


def test_network_with_no_connections(tmp_path: Path) -> None:
    """Test network metadata with no successful TS found."""
    ts_results = [
        {
            "pair_id": "0_1",
            "status": "failed",
            "error": "NEB did not converge",
        },
    ]

    network_file = save_ts_network_metadata(
        ts_results,
        str(tmp_path),
        composition=["Cu", "Cu"],
        minima_count=2,
    )

    with open(network_file, encoding="utf-8") as f:
        metadata = json.load(f)

    assert len(metadata["ts_connections"]) == 0
    assert metadata["statistics"]["successful_ts"] == 0


def test_save_ts_network_metadata_guards_nonfinite_floats(tmp_path: Path) -> None:
    """Non-finite required fields skip the edge; non-finite optional fields become null."""
    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "reactant_energy": -5.0,
            "product_energy": -4.8,
            "ts_energy": float("nan"),
            "barrier_height": 0.5,
            "neb_converged": True,
            "n_images": 5,
        },
        {
            "pair_id": "1_2",
            "status": "success",
            "reactant_energy": -4.8,
            "product_energy": -4.6,
            "ts_energy": -4.3,
            "barrier_height": 0.5,
            "barrier_forward": float("inf"),
            "barrier_reverse": float("-inf"),
            "neb_converged": True,
            "n_images": 5,
        },
    ]

    network_file = save_ts_network_metadata(
        ts_results,
        str(tmp_path),
        composition=["Cu", "Cu", "Cu"],
        minima_count=3,
    )
    raw_text = (tmp_path / "ts_network_metadata.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    metadata = json.loads(raw_text)
    assert network_file.endswith("ts_network_metadata.json")
    assert len(metadata["ts_connections"]) == 1
    conn = metadata["ts_connections"][0]
    assert conn["pair_id"] == "1_2"
    assert conn["barrier_forward"] is None
    assert conn["barrier_reverse"] is None


def test_compute_ts_statistics_requires_explicit_success_status() -> None:
    """Rows missing ``status`` must not be treated as successful."""
    stats = compute_ts_statistics(
        [
            {"barrier_height": 0.5, "neb_converged": True},
            {"status": "failed", "barrier_height": 0.1},
            {"status": "success", "barrier_height": 0.2, "neb_converged": True},
        ]
    )
    assert stats["successful_ts"] == 1
    assert stats["converged_ts"] == 1
    assert stats["min_barrier"] == 0.2
    assert stats["max_barrier"] == 0.2
    assert stats["avg_barrier"] == 0.2


def test_compute_ts_statistics_filters_non_finite_barriers() -> None:
    """Non-finite (NaN / Inf) barriers must not corrupt min/max/avg stats."""
    stats = compute_ts_statistics(
        [
            {
                "status": "success",
                "barrier_height": float("nan"),
                "neb_converged": True,
            },
            {
                "status": "success",
                "barrier_height": float("inf"),
                "neb_converged": True,
            },
            {
                "status": "success",
                "barrier_height": float("-inf"),
                "neb_converged": True,
            },
            {"status": "success", "barrier_height": 0.4, "neb_converged": True},
            {"status": "success", "barrier_height": 0.6, "neb_converged": True},
        ]
    )
    assert stats["successful_ts"] == 5
    assert stats["min_barrier"] == 0.4
    assert stats["max_barrier"] == 0.6
    assert stats["avg_barrier"] == 0.5


def test_canonical_ts_pair_keys_normalizes_reversed_numeric_pair_id() -> None:
    """Numeric ``i_j`` pair IDs canonicalize to ``min_max`` order."""
    from scgo.ts_search.ts_network import _canonical_ts_pair_keys

    assert _canonical_ts_pair_keys(pair_id="3_1") == (("pair_id", "1_3"),)
    assert _canonical_ts_pair_keys(pair_id="1_3") == (("pair_id", "1_3"),)
    assert _canonical_ts_pair_keys(pair_id="custom_edge") == (
        ("pair_id", "custom_edge"),
    )


def test_save_ts_network_metadata_handles_malformed_and_non_int_n_images(
    tmp_path: Path,
) -> None:
    """Malformed entries are skipped; ``n_images=None`` or ``'auto'`` coerce cleanly to 0."""
    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "reactant_energy": -5.0,
            "product_energy": -4.8,
            "ts_energy": None,
            "barrier_height": None,
            "neb_converged": True,
            "n_images": 5,
        },
        {
            "pair_id": "1_2",
            "status": "success",
            "reactant_energy": -4.8,
            "product_energy": -4.6,
            "ts_energy": -4.3,
            "barrier_height": 0.5,
            "neb_converged": True,
            "n_images": None,
        },
        {
            "pair_id": "2_3",
            "status": "success",
            "reactant_energy": -4.6,
            "product_energy": -4.4,
            "ts_energy": -4.1,
            "barrier_height": 0.5,
            "neb_converged": True,
            "n_images": "auto",
        },
    ]
    path = save_ts_network_metadata(
        ts_results, str(tmp_path), composition=["Cu", "Cu"], minima_count=4
    )
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    assert len(meta["ts_connections"]) == 2
    assert [c["n_images"] for c in meta["ts_connections"]] == [0, 0]


def test_persist_canonical_ts_entry_retries_operational_error_without_nested_swallow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an open connection, ``add_ts_to_database`` propagates OperationalError to outer retry."""
    import contextlib
    import sqlite3

    from ase import Atoms

    from scgo.ts_search import ts_network as net_mod

    tx_starts = 0
    add_attempts = 0
    demote_calls = 0

    class _FakeConnC:
        def select(self, **_kw: Any) -> list[Any]:
            return []

        def update(self, row_id: int, **_kw: Any) -> None:
            nonlocal demote_calls
            demote_calls += 1

    class _FakeDA:
        c = _FakeConnC()

        def add_relaxed_candidate(self, _atoms: Atoms) -> None:
            nonlocal add_attempts
            add_attempts += 1
            if add_attempts == 1:
                raise sqlite3.OperationalError("database is locked")

    @contextlib.contextmanager
    def _fake_tx(_da: Any):
        nonlocal tx_starts
        tx_starts += 1
        yield

    monkeypatch.setattr(net_mod, "database_transaction", _fake_tx)
    # Remove retry sleep so test stays instant.
    orig_retry = net_mod.database_retry

    def _fast_retry(fn: Any, **kw: Any) -> Any:
        from scgo.database.sync import RetryConfig

        kw["config"] = RetryConfig(max_retries=3, initial_delay=0.0, max_delay=0.0)
        return orig_retry(fn, **kw)

    monkeypatch.setattr(net_mod, "database_retry", _fast_retry)

    ok = net_mod._persist_canonical_ts_entry(
        _FakeDA(),
        atoms_for_db=Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
        entry={
            "pair_id": "0_1",
            "i": 0,
            "j": 1,
            "ts_energy": -1.0,
            "barrier": 0.4,
            "endpoint_prov": None,
            "neb_conv": True,
            "n_imaginary_modes": 1,
        },
        db_candidate="dummy.db",
        row_ids_to_demote=[7],
    )
    assert ok is True
    # Outer transaction retried once after OperationalError propagated from add_ts_to_database.
    assert tx_starts == 2
    assert add_attempts == 2
    assert demote_calls == 2


def test_strip_stale_ts_metadata_removes_inherited_minimum_kvp_keys() -> None:
    """TS DB rows do not inherit stale GO-minimum identity/relaxation KVPs."""
    from ase import Atoms

    from scgo.ts_search.ts_network import (
        _STALE_MINIMUM_KVP_KEYS,
        _strip_stale_ts_metadata,
    )

    expected_keys = {
        "unique_id",
        "confid",
        "fitness",
        "fitness_strategy",
        "final_fmax",
        "relax_converged",
        "relaxation_steps",
    }
    assert expected_keys.issubset(_STALE_MINIMUM_KVP_KEYS)

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms.info["key_value_pairs"] = {
        "unique_id": "abc123",
        "confid": 42,
        "fitness": -1.2,
        "fitness_strategy": "energy",
        "final_fmax": 0.01,
        "relax_converged": True,
        "relaxation_steps": 17,
        "keep_me": "ok",
    }
    _strip_stale_ts_metadata(atoms)
    assert atoms.info["key_value_pairs"] == {"keep_me": "ok"}


def test_save_ts_network_metadata_records_run_id_pointer(tmp_path: Path) -> None:
    """ts_network_metadata.json records current_run_id and run_metadata_relpath."""
    import json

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
