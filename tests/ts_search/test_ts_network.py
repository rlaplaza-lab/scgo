"""Tests for transition-state network metadata and statistics helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from scgo.ts_search.transition_state import compute_ts_statistics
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
    """Test saving TS network metadata."""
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
    assert metadata["statistics"]["successful_ts"] == 3
    assert metadata["statistics"]["converged_ts"] == 2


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


def test_network_statistics(
    sample_ts_results: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Test network statistics calculation."""
    network_file = save_ts_network_metadata(
        sample_ts_results,
        str(tmp_path),
        composition=["Cu", "Cu", "Cu"],
        minima_count=4,
    )

    with open(network_file, encoding="utf-8") as f:
        metadata = json.load(f)

    stats = metadata["statistics"]

    assert stats["total_ts_found"] == 3
    assert stats["successful_ts"] == 3
    assert stats["converged_ts"] == 2

    assert stats["min_barrier"] == pytest.approx(0.5, rel=1e-6)
    assert stats["max_barrier"] == pytest.approx(0.8, rel=1e-6)
    assert stats["avg_barrier"] == pytest.approx((0.5 + 0.5 + 0.8) / 3, rel=1e-6)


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
