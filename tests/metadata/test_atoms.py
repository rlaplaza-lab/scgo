"""Tests for structure tag encoding/decoding in ``scgo.metadata.atoms``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from scgo.metadata.atoms import get_tag, get_tags, set_tags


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
    assert tags["mapping"] == {"k": "v"}
    assert "skipped" not in tags
