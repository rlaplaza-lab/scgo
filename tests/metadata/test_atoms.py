"""Tests for structure tag encoding/decoding in ``scgo.metadata.atoms``."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms

from scgo.algorithms.basinhopping_go import _move_atoms
from scgo.metadata.atoms import (
    _encode_tag_value,
    compute_final_id,
    filter_by_tags,
    get_tag,
    get_tags,
    set_tags,
)
from scgo.utils.logging import TRACE


@pytest.mark.parametrize(
    "value",
    [
        "j:123",
        "j:[1, 2, 3]",
        'j:{"a": 1}',
        "j:true",
        "j:null",
        "j:",
        "plain_string",
        "0_1",
    ],
)
def test_string_tags_round_trip_including_json_prefix(value: str) -> None:
    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    set_tags(atoms, sample=value)
    decoded = get_tag(atoms, "sample")
    assert decoded == value
    assert type(decoded) is str
    assert get_tags(atoms)["sample"] == value


def test_structured_and_numpy_tags_round_trip() -> None:
    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    set_tags(
        atoms,
        count=np.int64(7),
        potential_energy=np.float64(-1.25),
        flag=np.bool_(True),
        items=[1, 2, 3],
        mapping={"k": "v"},
        skipped=None,
    )
    tags = get_tags(atoms)
    assert tags["count"] == 7 and type(tags["count"]) is int
    assert (
        tags["potential_energy"] == pytest.approx(-1.25)
        and type(tags["potential_energy"]) is float
    )
    assert tags["flag"] is True and type(tags["flag"]) is bool
    assert tags["items"] == [1, 2, 3]
    assert get_tag(atoms, "items") == [1, 2, 3]
    assert tags["mapping"] == {"k": "v"}
    assert get_tag(atoms, "mapping") == {"k": "v"}
    assert "skipped" not in tags


def test_set_tags_writes_run_id() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    set_tags(a, run_id="run_007")

    assert get_tag(a, "run_id") == "run_007"
    assert a.info["key_value_pairs"]["run_id"] == "run_007"


def test_set_tags_without_run_id() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    set_tags(a, generation=1)

    assert get_tag(a, "run_id") is None
    assert "run_id" not in a.info.get("key_value_pairs", {})


def test_set_tags_skips_none() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    set_tags(a, run_id="keep", generation=None)
    assert get_tag(a, "run_id") == "keep"
    assert "generation" not in a.info["key_value_pairs"]


def test_ambiguous_pair_id_round_trips_via_get_tag() -> None:
    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    set_tags(a, pair_id="0_1", ts_connects_minima="0_1")
    assert get_tag(a, "pair_id") == "0_1"
    assert get_tag(a, "ts_connects_minima") == "0_1"
    wire = a.info["key_value_pairs"]["pair_id"]
    assert wire != "0_1"
    assert wire.startswith("j:")


def test_plain_string_not_heuristically_json_decoded() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    set_tags(a, note='"hello"')
    assert get_tag(a, "note") == '"hello"'
    assert a.info["key_value_pairs"]["note"] == '"hello"'


class TestMetadataManagement:
    """Metadata helper functions."""

    def test_set_get_tag(self) -> None:
        atoms = Atoms("Pt3")
        set_tags(
            atoms,
            run_id="run_20260204_120000",
            generation=5,
            fitness=0.95,
        )

        assert get_tag(atoms, "run_id") == "run_20260204_120000"
        assert get_tag(atoms, "generation") == 5
        assert get_tag(atoms, "fitness") == pytest.approx(0.95)

    def test_get_tags(self) -> None:
        atoms = Atoms("Pt3")
        set_tags(atoms, run_id="test")

        all_meta = get_tags(atoms)
        assert "run_id" in all_meta

    def test_set_tags_merges_keys(self) -> None:
        atoms = Atoms("Pt3")
        set_tags(atoms, run_id="test")
        set_tags(atoms, generation=10)

        assert get_tag(atoms, "generation") == 10
        assert get_tag(atoms, "run_id") == "test"

    def test_filter_by_tags(self) -> None:
        atoms_list = []
        for i in range(5):
            atoms = Atoms("Pt3")
            set_tags(atoms, run_id=f"run_{i % 2}")
            atoms_list.append(atoms)

        filtered = filter_by_tags(atoms_list, run_id="run_0")
        assert len(filtered) == 3


def test_set_tags_emits_trace_per_call(caplog: pytest.LogCaptureFixture) -> None:
    """Each set_tags call emits a TRACE record."""
    root = logging.getLogger()
    prev_level = root.level
    root.setLevel(TRACE)
    try:
        caplog.set_level(TRACE)
        caplog.clear()

        a1 = Atoms("Pt", positions=[[0, 0, 0]])
        a2 = Atoms("Pt", positions=[[0, 0, 0]])

        set_tags(a1, generation=7, run_id="run_x", raw_score=-1.0)
        set_tags(a2, generation=7, run_id="run_x", raw_score=-2.0)

        trace_msgs = [
            r
            for r in caplog.records
            if r.levelno == TRACE and "Set tags on atoms" in r.getMessage()
        ]

        assert len(trace_msgs) == 2
    finally:
        root.setLevel(prev_level)


def test_compute_final_id_signed_zero_and_bh_move_clears_final_id() -> None:
    """Signed zero energy/coords hash identically and BH move clears parent final_id."""
    a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    assert compute_final_id(a, 0.0) == compute_final_id(a, -0.0)

    neg_tiny = Atoms("Pt2", positions=[[-1e-12, 0.0, 0.0], [2.5, -1e-12, 0.0]])
    pos_tiny = Atoms("Pt2", positions=[[1e-12, 0.0, 0.0], [2.5, 1e-12, 0.0]])
    assert compute_final_id(neg_tiny, -5.0) == compute_final_id(pos_tiny, -5.0)

    set_tags(a, final_id="parent-fid")
    moved, _desc = _move_atoms(
        a, dr=0.2, move_fraction=1.0, rng=np.random.default_rng(1)
    )
    assert get_tag(moved, "final_id") is None
    assert get_tag(a, "final_id") == "parent-fid"


def test_encode_tag_value_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _encode_tag_value("raw_score", float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        _encode_tag_value("raw_score", float("inf"))
    with pytest.raises(ValueError):
        _encode_tag_value("nested", [1.0, float("nan")])
