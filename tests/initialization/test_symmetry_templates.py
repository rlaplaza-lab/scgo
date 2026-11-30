"""Tests for Wyckoff-assembled symmetry templates."""

from __future__ import annotations

import numpy as np
import pytest

from scgo.initialization.initializers import _calculate_template_weight
from scgo.initialization.symmetry_templates import (
    generate_symmetry_template_for_group,
    generate_symmetry_template_matches,
    parse_symmetry_template_type,
    symmetry_template_type,
)
from scgo.initialization.templates import (
    generate_template_matches,
    generate_template_structure,
)
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.policy import contains_required_point_group, iter_finite_point_groups

pytestmark = pytest.mark.requires_molsymm


def test_iter_finite_point_groups_excludes_c1_and_infinite() -> None:
    groups = iter_finite_point_groups()
    assert "C1" not in groups
    assert "Cinfv" not in groups
    assert "Dinfh" not in groups
    assert "Kh" not in groups
    assert "Oh" in groups
    assert "Ih" in groups
    assert "Cs" in groups


def test_non_magic_size_returns_symmetry_templates(rng) -> None:
    # 16 is outside MAGIC_NUMBER_TOLERANCE of 13 and 19.
    matches = generate_template_matches(
        ["Pt"] * 16, 16, rng=rng, include_exact=True, include_near=True
    )
    assert matches
    types = {a.info.get("template_type") for a in matches}
    assert all(isinstance(t, str) and t.startswith("symmetry:") for t in types)
    assert "C1" not in {parse_symmetry_template_type(t) for t in types if t}


def test_magic_size_keeps_polyhedra_and_symmetry(rng) -> None:
    composition = ["Pt"] * 13
    matches = generate_template_matches(
        composition, 13, rng=rng, include_exact=True, include_near=False
    )
    types = {a.info.get("template_type") for a in matches}
    assert "icosahedron" in types
    assert "symmetry:Ih" in types or "symmetry:Oh" in types
    for atoms in matches:
        assert len(atoms) == 13
        assert list(atoms.get_chemical_symbols()) == composition


def test_symmetry_template_deterministic_for_group() -> None:
    composition = ["Pt"] * 13
    a = generate_symmetry_template_for_group(composition, "Oh")
    b = generate_symmetry_template_for_group(composition, "Oh")
    assert a is not None and b is not None
    assert np.allclose(a.get_positions(), b.get_positions())
    assert a.info["template_type"] == symmetry_template_type("Oh")


def test_strict_clash_factor_miss_does_not_poison_default_cache() -> None:
    composition = ["Pt"] * 13
    # An unrealistically strict clash floor rejects the Wyckoff seed.
    assert (
        generate_symmetry_template_for_group(
            composition, "Oh", min_distance_factor=10.0
        )
        is None
    )
    recovered = generate_symmetry_template_for_group(composition, "Oh")
    assert recovered is not None
    assert recovered.info["template_type"] == symmetry_template_type("Oh")


def test_c1_never_emitted() -> None:
    assert generate_symmetry_template_for_group(["Pt"] * 6, "C1") is None
    matches = generate_symmetry_template_matches(["Pt"] * 6)
    assert all(
        parse_symmetry_template_type(a.info["template_type"]) != "C1" for a in matches
    )


def test_impossible_cases_contribute_nothing() -> None:
    assert generate_symmetry_template_for_group(["Pt"], "Oh") is None
    assert generate_symmetry_template_matches([]) == []
    assert generate_symmetry_template_for_group(["Pt", "Au"], "Ih") is None


def test_alloy_d3h_candidate_has_required_point_group() -> None:
    composition = ["Pt", "Pt", "Pt", "Au", "Au", "Au"]
    atoms = generate_symmetry_template_for_group(composition, "D3h")
    assert atoms is not None
    assert atoms.info["template_type"] == "symmetry:D3h"
    sym = analyze_cluster_symmetry(atoms)
    assert contains_required_point_group(
        sym.point_group, "D3h", detected_subgroups=sym.subgroups
    )


def test_icosahedron_weight_exceeds_symmetry_cs() -> None:
    w_ico = _calculate_template_weight("icosahedron", 1, {"icosahedron": 1}, 2)
    w_cs = _calculate_template_weight("symmetry:Cs", 1, {"symmetry:Cs": 1}, 2)
    assert w_ico > w_cs


def test_generate_template_structure_symmetry_type() -> None:
    atoms = generate_template_structure(["Pt"] * 13, 13, template_type="symmetry:Oh")
    assert atoms is not None
    assert atoms.info["template_type"] == "symmetry:Oh"


def test_include_near_false_still_adds_symmetry(rng) -> None:
    matches = generate_template_matches(
        ["Pt"] * 16, 16, rng=rng, include_exact=True, include_near=False
    )
    assert matches
    assert all(
        str(a.info.get("template_type")).startswith("symmetry:") for a in matches
    )


def test_include_exact_false_skips_symmetry(rng) -> None:
    matches = generate_template_matches(
        ["Pt"] * 16, 16, rng=rng, include_exact=False, include_near=True
    )
    assert matches == []
