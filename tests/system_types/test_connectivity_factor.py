"""Unit tests for float / dict connectivity-factor specs."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.geometry_helpers import bonded_pairs, is_cluster_connected
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types.connectivity_factor import (
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
    bond_thresholds_for_cross_pairs,
    bond_thresholds_for_pairs,
    bond_thresholds_to_atom,
    format_connectivity_factor,
    max_connectivity_scale,
    min_connectivity_scale,
    normalize_connectivity_factor,
    pair_bond_threshold,
)


def test_normalize_float() -> None:
    n = normalize_connectivity_factor(1.8)
    assert n.global_factor == 1.8
    assert n.element_items == ()
    assert n.pair_items == ()
    assert format_connectivity_factor(n) == "1.80"


def test_normalize_numpy_float64() -> None:
    n = normalize_connectivity_factor(np.float64(1.4))
    assert n.global_factor == pytest.approx(1.4)


def test_normalize_element_dict() -> None:
    n = normalize_connectivity_factor({"Pt": 1.8, "C": 1.4})
    assert n.global_factor is None
    assert n.element_factors == {"C": 1.4, "Pt": 1.8}
    r_pt, r_c, r_o = (
        get_covalent_radius("Pt"),
        get_covalent_radius("C"),
        get_covalent_radius("O"),
    )
    assert pair_bond_threshold(r_pt, r_c, "Pt", "C", n) == pytest.approx(
        r_pt * 1.8 + r_c * 1.4
    )
    # Missing symbol falls back to CONNECTIVITY_FACTOR.
    assert pair_bond_threshold(r_pt, r_o, "Pt", "O", n) == pytest.approx(
        r_pt * 1.8 + r_o * CONNECTIVITY_FACTOR
    )


def test_normalize_pair_tuple_and_string() -> None:
    """Pair keys may be tuple or ``'A-B'`` strings in either order; all normalize equally."""
    r_pt, r_c = get_covalent_radius("Pt"), get_covalent_radius("C")
    specs = [
        normalize_connectivity_factor({key: 2.0})
        for key in (("Pt", "C"), ("C", "Pt"), "Pt-C", "C-Pt")
    ]
    assert all(s == specs[0] for s in specs[1:])
    assert pair_bond_threshold(r_pt, r_c, "Pt", "C", specs[0]) == pytest.approx(
        (r_pt + r_c) * 2.0
    )
    # Identical duplicate reversed keys are accepted cleanly.
    dup_same = normalize_connectivity_factor({"Pt-C": 1.8, ("C", "Pt"): 1.8})
    assert dup_same == normalize_connectivity_factor({"Pt-C": 1.8})


def test_normalize_rejects_conflicting_pair_keys() -> None:
    with pytest.raises(SCGOValidationError, match="conflicting values"):
        normalize_connectivity_factor({"Pt-C": 1.8, "C-Pt": 1.2})
    with pytest.raises(SCGOValidationError, match="conflicting values"):
        normalize_connectivity_factor({("Pt", "C"): 1.8, "Pt-C": 1.2})


def test_mixed_pair_overrides_element() -> None:
    r_pt, r_c = get_covalent_radius("Pt"), get_covalent_radius("C")
    n = normalize_connectivity_factor({"Pt": 1.4, "C": 1.4, "Pt-C": 2.0})
    assert pair_bond_threshold(r_pt, r_c, "Pt", "C", n) == pytest.approx(
        (r_pt + r_c) * 2.0
    )
    assert pair_bond_threshold(r_pt, r_pt, "Pt", "Pt", n) == pytest.approx(
        r_pt * 1.4 + r_pt * 1.4
    )
    mat = bond_threshold_matrix(np.array([r_pt, r_c, r_pt]), ["Pt", "C", "Pt"], n)
    assert mat[0, 1] == pytest.approx((r_pt + r_c) * 2.0)
    assert mat[0, 2] == pytest.approx(r_pt * 1.4 + r_pt * 1.4)


@pytest.mark.parametrize(
    ("bad_spec", "match"),
    [
        ({}, "mapping must not be empty"),
        (0, "positive"),
        (0.0, "positive"),
        (-1.0, "positive"),
        (math.nan, "positive"),
        (math.inf, "positive"),
        (-math.inf, "positive"),
        (True, "float or a mapping"),
        (False, "float or a mapping"),
        ({"Pt": -1.0}, "positive"),
        ({"Pt": 0.0}, "positive"),
        ({"Pt": math.nan}, "positive"),
        ({"Pt": math.inf}, "positive"),
        ({"Pt": True}, "positive"),
        ({"Pt-C": False}, "positive"),
        ({"Pt-C-O": 1.5}, "element symbol"),
        ("1.4", "float or a mapping"),
    ],
)
def test_normalize_rejects_invalid(bad_spec: object, match: str) -> None:
    with pytest.raises(SCGOValidationError, match=match) as exc_info:
        normalize_connectivity_factor(bad_spec)  # type: ignore[arg-type]
    assert "connectivity_factor connectivity_factor" not in str(exc_info.value)


def test_normalized_connectivity_factor_invariants_and_pickle() -> None:
    with pytest.raises(SCGOValidationError, match="either global_factor alone"):
        NormalizedConnectivityFactor(
            global_factor=1.2,
            element_items=(("Pt", 1.5),),
            pair_items=(),
        )
    with pytest.raises(SCGOValidationError, match="either global_factor alone"):
        NormalizedConnectivityFactor(
            global_factor=None,
            element_items=(),
            pair_items=(),
        )
    spec = normalize_connectivity_factor({"Pt": 1.5, "Pt-C": 2.0})
    assert hash(spec) == hash(pickle.loads(pickle.dumps(spec)))
    assert pickle.loads(pickle.dumps(spec)) == spec
    with pytest.raises(TypeError):
        spec.element_factors["Au"] = 1.0  # type: ignore[index]


def test_same_element_pair_override_and_vectorized_1d_and_cross() -> None:
    r_pt = get_covalent_radius("Pt")
    r_c = get_covalent_radius("C")
    r_o = get_covalent_radius("O")
    spec = normalize_connectivity_factor({"Pt": 1.3, "Pt-Pt": 2.0, "Pt-C": 1.8})

    radii = np.array([r_pt, r_pt, r_c, r_o], dtype=float)
    symbols = ["Pt", "Pt", "C", "O"]

    mat = bond_threshold_matrix(radii, symbols, spec)
    assert np.all(np.diag(mat) == 0.0)
    assert mat[0, 1] == pytest.approx((r_pt + r_pt) * 2.0)
    assert mat[1, 0] == pytest.approx((r_pt + r_pt) * 2.0)
    assert mat[0, 2] == pytest.approx((r_pt + r_c) * 1.8)
    assert mat[2, 0] == pytest.approx((r_pt + r_c) * 1.8)
    assert mat[0, 3] == pytest.approx(r_pt * 1.3 + r_o * CONNECTIVITY_FACTOR)
    assert mat[2, 3] == pytest.approx((r_c + r_o) * CONNECTIVITY_FACTOR)

    i_idx = np.array([0, 0, 2, 0, 2], dtype=int)
    j_idx = np.array([1, 2, 0, 3, 3], dtype=int)
    one_d = bond_thresholds_for_pairs(radii, symbols, i_idx, j_idx, spec)
    expected_1d = np.array(
        [mat[i, j] for i, j in zip(i_idx, j_idx, strict=True)], dtype=float
    )
    assert np.allclose(one_d, expected_1d)

    radii_a = np.array([r_pt, r_c], dtype=float)
    syms_a = ["Pt", "C"]
    radii_b = np.array([r_pt, r_c, r_o], dtype=float)
    syms_b = ["Pt", "C", "O"]

    cross = bond_threshold_cross_matrix(radii_a, syms_a, radii_b, syms_b, spec)
    assert cross.shape == (2, 3)
    assert cross[0, 0] == pytest.approx((r_pt + r_pt) * 2.0)
    assert cross[0, 1] == pytest.approx((r_pt + r_c) * 1.8)
    assert cross[1, 0] == pytest.approx((r_c + r_pt) * 1.8)
    assert cross[0, 2] == pytest.approx(r_pt * 1.3 + r_o * CONNECTIVITY_FACTOR)
    assert cross[1, 1] == pytest.approx((r_c + r_c) * CONNECTIVITY_FACTOR)

    ci = np.array([0, 0, 1, 0, 1], dtype=int)
    cj = np.array([0, 1, 0, 2, 1], dtype=int)
    cross_1d = bond_thresholds_for_cross_pairs(
        radii_a, syms_a, ci, radii_b, syms_b, cj, spec
    )
    expected_cross_1d = np.array(
        [cross[i, j] for i, j in zip(ci, cj, strict=True)], dtype=float
    )
    assert np.allclose(cross_1d, expected_cross_1d)

    to_pt = bond_thresholds_to_atom(radii_b, syms_b, r_pt, "Pt", spec)
    assert np.allclose(to_pt, cross[0])


def test_min_max_scale() -> None:
    n = normalize_connectivity_factor({"Pt": 1.2, "C": 1.8, "Pt-C": 2.5})
    assert min_connectivity_scale(n) == pytest.approx(1.2)
    assert max_connectivity_scale(n) == pytest.approx(2.5)

    all_mapped = normalize_connectivity_factor({"Pt": 1.35, "C": 1.45})
    assert min_connectivity_scale(all_mapped, ["Pt", "C"]) == pytest.approx(1.35)
    assert max_connectivity_scale(all_mapped, ["Pt", "C"]) == pytest.approx(1.45)
    assert min_connectivity_scale(all_mapped, ["Pt", "O"]) == pytest.approx(1.2)


def test_bonded_pairs_honor_pair_override() -> None:
    """Pt–C distance bonded only under a pair override, not under the 1.2 default."""
    r_pt, r_c = get_covalent_radius("Pt"), get_covalent_radius("C")
    # Midway between 1.4× and 1.8× thresholds.
    d = (r_pt + r_c) * 1.6
    atoms = Atoms(
        "PtC",
        positions=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    assert not is_cluster_connected(atoms, CONNECTIVITY_FACTOR)
    assert is_cluster_connected(atoms, {"Pt-C": 1.8})
    i_idx, j_idx = bonded_pairs(atoms, {"Pt-C": 1.8}, use_mic=False)
    assert len(i_idx) == 1


def test_normalize_connectivity_factor_rejects_invalid_element_case_and_np_bool() -> (
    None
):
    """Element symbols are case-sensitive and numpy booleans are rejected."""
    with pytest.raises(SCGOValidationError, match="unknown element"):
        normalize_connectivity_factor({"PT": 1.5})
    with pytest.raises(SCGOValidationError, match="unknown element"):
        normalize_connectivity_factor({"Pt-c": 1.5})
    with pytest.raises(SCGOValidationError, match="float or a mapping"):
        normalize_connectivity_factor(np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(SCGOValidationError, match="positive"):
        normalize_connectivity_factor({"Pt": np.bool_(False)})  # type: ignore[dict-item]


def test_normalized_connectivity_factor_post_init_validation() -> None:
    """Direct NormalizedConnectivityFactor construction validates and canonicalizes inputs."""
    with pytest.raises(SCGOValidationError, match="positive"):
        NormalizedConnectivityFactor(
            global_factor=-1.0, element_items=(), pair_items=()
        )
    with pytest.raises(SCGOValidationError, match="positive"):
        NormalizedConnectivityFactor(
            global_factor=np.bool_(True),  # type: ignore[arg-type]
            element_items=(),
            pair_items=(),
        )
    with pytest.raises(SCGOValidationError, match="unknown element"):
        NormalizedConnectivityFactor(
            global_factor=None,
            element_items=(("PT", 1.5),),
            pair_items=(),
        )
    with pytest.raises(SCGOValidationError, match="conflicting values"):
        NormalizedConnectivityFactor(
            global_factor=None,
            element_items=(("Pt", 1.5), ("Pt", 2.0)),
            pair_items=(),
        )
    with pytest.raises(SCGOValidationError, match="unknown element"):
        NormalizedConnectivityFactor(
            global_factor=None,
            element_items=(),
            pair_items=((("Pt", "c"), 1.5),),
        )
    with pytest.raises(SCGOValidationError, match="conflicting values"):
        NormalizedConnectivityFactor(
            global_factor=None,
            element_items=(),
            pair_items=((("Pt", "C"), 1.5), (("C", "Pt"), 2.0)),
        )

    canonical = NormalizedConnectivityFactor(
        global_factor=None,
        element_items=(("Pt", 1.6), ("C", 1.3)),
        pair_items=((("Pt", "C"), 1.8),),
    )
    assert canonical.element_items == (("C", 1.3), ("Pt", 1.6))
    assert canonical.pair_items == ((("C", "Pt"), 1.8),)
