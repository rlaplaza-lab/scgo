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
from scgo.metadata.atoms import get_tag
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


def test_symmetry_template_default_cell_scales_for_large_cluster() -> None:
    """cell_side=None must scale dynamically via compute_cell_side, not clip at 20 Å."""
    from scgo.initialization.initializers import compute_cell_side

    comp = ["Pt"] * 55
    atoms = generate_symmetry_template_for_group(comp, "Ih")
    assert atoms is not None
    expected = compute_cell_side(comp)
    assert float(atoms.cell.lengths()[0]) == pytest.approx(expected, rel=1e-3)
    assert float(atoms.cell.lengths()[0]) > 20.0


def test_symmetry_template_cache_returns_deep_copied_info() -> None:
    """Mutating nested info['key_value_pairs'] must not pollute cached symmetry templates."""
    comp = ["Pt"] * 13
    first = generate_symmetry_template_for_group(comp, "Oh")
    assert first is not None
    first.info.setdefault("key_value_pairs", {})["gaid"] = 999
    second = generate_symmetry_template_for_group(comp, "Oh")
    assert second is not None
    assert "gaid" not in second.info.get("key_value_pairs", {})


def test_symmetry_template_enforces_blmin_ratio() -> None:
    """Even with loose min_distance_factor, GA blmin_ratio is enforced."""
    from tests.helpers import cluster_passes_ga_blmin

    comp = ["La"] * 2 + ["Ni"] * 6
    atoms = generate_symmetry_template_for_group(
        comp,
        "D2h",
        min_distance_factor=0.4,
        blmin_ratio=0.7,
    )
    assert atoms is not None
    assert cluster_passes_ga_blmin(atoms, 0.7)


def test_generate_template_structure_symmetry_honors_loose_min_distance_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generate_template_structure('symmetry:<PG>') forwards blmin_ratio=None so mdf<0.7 works."""
    from scgo.initialization import symmetry_templates as st_mod
    from scgo.initialization.templates import generate_template_structure

    captured: dict[str, object] = {}
    real_gen = st_mod.generate_symmetry_template_for_group

    def _spy(*args, **kwargs):
        captured.update(kwargs)
        return real_gen(*args, **kwargs)

    monkeypatch.setattr(st_mod, "generate_symmetry_template_for_group", _spy)
    atoms = generate_template_structure(
        ["Pt"] * 6,
        6,
        template_type="symmetry:Oh",
        min_distance_factor=0.5,
    )
    assert atoms is not None
    assert len(atoms) == 6
    assert captured["min_distance_factor"] == pytest.approx(0.5)
    assert captured["blmin_ratio"] is None


def test_target_point_group_template_matches_only_compatible_templates(rng) -> None:
    """target_point_group filters polyhedra strictly and supports centered singleton alloys."""
    # Pt6 Oh: octahedron + symmetry:Oh
    matches_pt6 = generate_template_matches(
        ["Pt"] * 6, 6, rng=rng, target_point_group="Oh", symmetry_tol=1e-2
    )
    assert matches_pt6
    for atoms in matches_pt6:
        sym = analyze_cluster_symmetry(atoms, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, "Oh", detected_subgroups=sym.subgroups
        )

    # Au1Pt12 Ih: center-singleton placement preserves Ih on icosahedron
    comp_alloy = ["Au"] + ["Pt"] * 12
    matches_alloy = generate_template_matches(
        comp_alloy, 13, rng=rng, target_point_group="Ih", symmetry_tol=1e-2
    )
    assert any(a.info.get("template_type") == "icosahedron" for a in matches_alloy)
    for atoms in matches_alloy:
        sym = analyze_cluster_symmetry(atoms, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, "Ih", detected_subgroups=sym.subgroups
        )


def test_platonic_symmetry_templates_build_all_feasible_sizes() -> None:
    """Regression for high-miss-rate Platonic groups (T, Td, Oh, Ih) across sizes."""
    # Previously missed sizes in T (12, 17, 19, 20, 21, 23, 24, 25, 35, 45, 55)
    for n in (12, 17, 19, 20, 21, 23, 24, 25, 35, 45, 55):
        atoms = generate_symmetry_template_for_group(["Pt"] * n, "T")
        assert atoms is not None, f"Expected T template for Pt{n}"
        sym = analyze_cluster_symmetry(atoms, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, "T", detected_subgroups=sym.subgroups
        )

    for n in (12, 17, 20, 25):
        atoms = generate_symmetry_template_for_group(["Pt"] * n, "Td")
        assert atoms is not None, f"Expected Td template for Pt{n}"

    # Oh: feasible sizes build; mathematically impossible Frobenius gaps (10, 11) return None
    for n in (12, 13, 19, 24, 25):
        assert generate_symmetry_template_for_group(["Pt"] * n, "Oh") is not None
    for n in (10, 11):
        assert generate_symmetry_template_for_group(["Pt"] * n, "Oh") is None

    # Ih: feasible sizes build; mathematically impossible gaps (14, 15) return None
    for n in (12, 13, 20, 21, 24, 25, 30, 55):
        assert generate_symmetry_template_for_group(["Pt"] * n, "Ih") is not None
    for n in (14, 15):
        assert generate_symmetry_template_for_group(["Pt"] * n, "Ih") is None


def test_symmetry_template_cache_shared_across_retry_on_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """retry_on_miss=False and retry_on_miss=True share the cache entry on hit."""
    from scgo.initialization import symmetry_templates as st_mod
    from scgo.utils.cache import get_global_cache

    get_global_cache().clear_namespace(st_mod._CACHE_NS)
    calls = 0
    real_build = st_mod.build_wyckoff_cluster

    def _spy_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(st_mod, "build_wyckoff_cluster", _spy_build)
    first = generate_symmetry_template_for_group(["Pt"] * 6, "Oh", retry_on_miss=False)
    second = generate_symmetry_template_for_group(["Pt"] * 6, "Oh", retry_on_miss=True)
    assert first is not None and second is not None
    assert calls == 1
    assert np.allclose(first.get_positions(), second.get_positions())


def test_large_alloy_d2h_and_monatomic_kh_symmetry_templates() -> None:
    """Pt12Au12 D2h succeeds via Wyckoff sampling with point_group tag; Pt1 Kh succeeds."""
    comp = ["Pt"] * 12 + ["Au"] * 12
    d2h = generate_symmetry_template_for_group(comp, "D2h")
    assert d2h is not None
    assert len(d2h) == 24
    assert d2h.get_chemical_symbols() == comp
    pg_tag = get_tag(d2h, "point_group")
    assert isinstance(pg_tag, str)
    assert contains_required_point_group(pg_tag, "D2h")

    kh = generate_symmetry_template_for_group(["Pt"], "Kh")
    assert kh is not None
    assert len(kh) == 1
    assert kh.get_chemical_symbols() == ["Pt"]
    assert kh.info["template_type"] == symmetry_template_type("Kh")
