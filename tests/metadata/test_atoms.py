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


def test_set_get_merge_and_filter_tags() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    set_tags(a, run_id="run_007", generation=None)
    assert get_tag(a, "run_id") == "run_007"
    assert a.info["key_value_pairs"]["run_id"] == "run_007"
    assert "generation" not in a.info["key_value_pairs"]

    set_tags(a, generation=10)
    assert get_tag(a, "run_id") == "run_007"
    assert get_tag(a, "generation") == 10
    assert get_tags(a) == {"run_id": "run_007", "generation": 10}

    atoms_list = []
    for i in range(5):
        atoms = Atoms("Pt3")
        set_tags(atoms, run_id=f"run_{i % 2}")
        atoms_list.append(atoms)
    assert len(filter_by_tags(atoms_list, run_id="run_0")) == 3


def test_ambiguous_pair_id_and_plain_quoted_string_round_trip() -> None:
    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    set_tags(a, pair_id="0_1", ts_connects_minima="0_1", note='"hello"')
    assert get_tag(a, "pair_id") == "0_1"
    assert get_tag(a, "ts_connects_minima") == "0_1"
    wire = a.info["key_value_pairs"]["pair_id"]
    assert wire != "0_1" and wire.startswith("j:")
    assert get_tag(a, "note") == '"hello"'
    assert a.info["key_value_pairs"]["note"] == '"hello"'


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
    with pytest.raises(ValueError, match="Out of range float values"):
        _encode_tag_value("nested", [1.0, float("nan")])


def test_ensure_final_id_reraises_runtime_and_oom_and_guards_non_finite() -> None:
    """ensure_final_id propagates SCGORuntimeError/CUDA OOM and drops non-finite energies."""
    from scgo.exceptions import SCGORuntimeError
    from scgo.metadata.atoms import ensure_final_id

    class _BoomCalc:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def get_potential_energy(self, _atoms: Atoms, **_kwargs: object) -> float:
            raise self._exc

    atoms_rt = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms_rt.calc = _BoomCalc(SCGORuntimeError("fatal runtime failure"))  # type: ignore[assignment]
    with pytest.raises(SCGORuntimeError, match="fatal runtime failure"):
        ensure_final_id(atoms_rt)

    atoms_oom = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms_oom.calc = _BoomCalc(RuntimeError("CUDA out of memory"))  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        ensure_final_id(atoms_oom)

    class _NanCalc:
        def get_potential_energy(self, _atoms: Atoms, **_kwargs: object) -> float:
            return float("nan")

    atoms_nan = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms_nan.calc = _NanCalc()  # type: ignore[assignment]
    fid_nan = ensure_final_id(atoms_nan)
    assert fid_nan == compute_final_id(atoms_nan, None)

    atoms_inf = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    fid_inf = ensure_final_id(atoms_inf, energy=float("inf"))
    assert fid_inf == compute_final_id(atoms_inf, None)


@pytest.mark.parametrize(
    ("positions", "cell", "pbc"),
    [
        ([[0.5, 1.0, 2.0], [3.5, 2.0, -1.0]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]], False),
        (
            [[0.5, 1.0, 2.0], [3.5, 2.0, -1.0]],
            [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            False,
        ),
        ([[0.5, 1.0, 2.0], [3.5, 2.0, 4.0]], [[8, 2, 0], [1, 9, 0], [0, 0, 12]], True),
        (
            [[0.5, 1.0, 2.0], [3.5, 2.0, 4.0]],
            [[-10, 0, 0], [0, 10, 0], [0, 0, 10]],
            False,
        ),
        (
            [[0.5, 1.0, 2.0], [3.5, 2.0, 4.0]],
            [[10, 0, 0], [0, 10, 0], [0, 0, 0]],
            [True, True, False],
        ),
        ([[1.0, 2.0, 3.0]], [[10, 0, 0], [0, 10, 0], [0, 0, 10]], False),
    ],
)
def test_centered_positions_for_final_id_matches_ase_center(
    positions: list[list[float]], cell: list[list[float]], pbc: bool | list[bool]
) -> None:
    """Hand-ported centering for final_id matches ASE Atoms.center()."""
    from scgo.metadata.atoms import _centered_positions_for_final_id

    atoms = Atoms("Pt" * len(positions), positions=positions, cell=cell, pbc=pbc)
    ref = atoms.copy()
    ref.center()
    np.testing.assert_allclose(
        _centered_positions_for_final_id(atoms), ref.get_positions(), atol=1e-12
    )
