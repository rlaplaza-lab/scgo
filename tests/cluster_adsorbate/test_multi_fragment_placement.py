"""Multi-fragment adsorbate placement and feasibility validation."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from numpy.random import default_rng

from scgo.cluster_adsorbate.feasibility import (
    estimate_core_site_capacity,
    estimate_fragment_footprint_radius,
    validate_adsorbate_placement_feasibility,
)
from scgo.cluster_adsorbate.hierarchical import (
    build_hierarchical_core_fragment_cluster,
    build_hierarchical_core_fragment_cluster_batch,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_vdw_radius
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.system_types import (
    AdsorbateDefinition,
    resolve_adsorbate_fragments,
)
from scgo.system_types.composition import build_adsorbate_definition_from_inputs
from tests.helpers import oh_template

_SITE_TYPE_VOCABULARY = {"vertex", "edge", "facet", "directional_fallback"}


def _shifted_oh(offset_x: float) -> Atoms:
    frag = oh_template()
    frag.positions[:, 0] += offset_x
    return frag


def test_resolve_rejects_combined_template_for_multiple_fragments() -> None:
    combined = oh_template() + _shifted_oh(2.2)
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    with pytest.raises(SCGOValidationError, match="one combined adsorbate template"):
        resolve_adsorbate_fragments(combined, ads_def)


def test_adsorbate_only_batch_records_site_type() -> None:
    """Later adsorbate-only structures must see sites used earlier in the batch."""
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    counts = {"vertex": 0, "edge": 0, "facet": 0, "directional_fallback": 0}
    batch = build_hierarchical_core_fragment_cluster_batch(
        ads_def,
        default_rng(3),
        "**/*.db",
        [oh_template(), _shifted_oh(2.2)],
        None,
        n_structures=2,
        max_placement_attempts=200,
        batch_site_counts=counts,
        n_jobs=1,
    )
    assert len(batch) == 2
    assert sum(counts.values()) == 2
    stamped = Counter(get_tag(atoms, "adsorbate_site_type") for atoms in batch)
    assert set(stamped).issubset(_SITE_TYPE_VOCABULARY)
    assert {k: v for k, v in counts.items() if v > 0} == dict(stamped)


def test_gas_hierarchical_places_two_oh_separately() -> None:
    mobile = ["Pt", "Pt", "Pt", "O", "H", "O", "H"]
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    rng = default_rng(11)
    out = build_hierarchical_core_fragment_cluster(
        ads_def,
        rng,
        "**/*.db",
        [oh_template(), oh_template()],
        None,
        cluster_init_vacuum=8.0,
        init_mode="random_spherical",
        max_placement_attempts=500,
    )
    assert out is not None
    assert out.get_chemical_symbols() == mobile
    o_indices = [i for i, s in enumerate(out.get_chemical_symbols()) if s == "O"]
    o_positions = out.get_positions()[o_indices]
    assert len(o_positions) == 2
    assert float(np.linalg.norm(o_positions[0] - o_positions[1])) > 1.0
    ok, err = validate_cluster_structure(out, BLMIN_RATIO_DEFAULT, CONNECTIVITY_FACTOR)
    assert ok, err
    # Per-fragment site metadata must be recorded and drawn from the known
    # site-type vocabulary (folded from the deleted test_multi_fragment_site_metadata).
    site_types = get_tag(out, "adsorbate_site_types_json")
    assert site_types is not None
    assert len(site_types) == 2
    assert all(isinstance(t, str) and t in _SITE_TYPE_VOCABULARY for t in site_types)


def test_hierarchical_site_core_stays_metal_core(monkeypatch) -> None:
    """Later fragments must place on the original core, not the growing combined system."""
    from scgo.cluster_adsorbate import placement as placement_mod

    site_core_lens: list[int] = []
    real_place = placement_mod.place_fragment_on_cluster

    def _tracking_place(*args, **kwargs):
        site_core = kwargs.get("site_core")
        assert site_core is not None
        site_core_lens.append(len(site_core))
        return real_place(*args, **kwargs)

    monkeypatch.setattr(placement_mod, "place_fragment_on_cluster", _tracking_place)

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    out = build_hierarchical_core_fragment_cluster(
        ads_def,
        default_rng(11),
        "**/*.db",
        [oh_template(), oh_template()],
        None,
        cluster_init_vacuum=8.0,
        init_mode="random_spherical",
        max_placement_attempts=500,
    )
    assert out is not None
    assert site_core_lens
    assert all(n == 3 for n in site_core_lens)


def test_feasibility_rejects_too_many_fragments_on_tiny_core() -> None:
    cap_pt1_oh = estimate_core_site_capacity(["Pt"], [oh_template()])
    with pytest.raises(SCGOValidationError, match="heuristic site capacity"):
        validate_adsorbate_placement_feasibility(
            ["Pt"],
            [2] * (cap_pt1_oh + 1),
            [oh_template()] * (cap_pt1_oh + 1),
        )


def test_feasibility_capacity_is_monotonic_and_supports_anchor_index() -> None:
    """Solid-angle core capacity never decreases with core size and accepts Pt(CO)4 / Pt4H6."""
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]], pbc=False)
    h_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]], pbc=False)
    validate_adsorbate_placement_feasibility(["Pt"], [2] * 4, [co] * 4)
    validate_adsorbate_placement_feasibility(["Pt"] * 4, [1] * 6, [h_atom] * 6)

    capacities: list[int] = []
    for n_core in range(1, 10):
        expected_cap = estimate_core_site_capacity(
            ["Pt"] * n_core, adsorbate_fragment_lengths=[1]
        )
        validate_adsorbate_placement_feasibility(["Pt"] * n_core, [1] * expected_cap)
        with pytest.raises(SCGOValidationError, match="heuristic site capacity"):
            validate_adsorbate_placement_feasibility(
                ["Pt"] * n_core, [1] * (expected_cap + 1)
            )
        capacities.append(expected_cap)
    assert capacities == sorted(capacities)

    tri = Atoms(
        "COH",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.16, 0.0, 0.0]],
        pbc=False,
    )
    vdw_pad = max(get_vdw_radius(s) for s in ("C", "O", "H"))
    r_end = estimate_fragment_footprint_radius(tri, anchor_index=0)
    r_center = estimate_fragment_footprint_radius(tri, anchor_index=1)
    assert r_end > r_center
    assert r_end == pytest.approx(2.16 + vdw_pad, abs=1e-12)
    assert r_center == pytest.approx(1.2 + vdw_pad, abs=1e-12)
    with pytest.raises(SCGOValidationError, match="anchor_index"):
        estimate_fragment_footprint_radius(tri, anchor_index=3)
    with pytest.raises(SCGOValidationError, match="anchor_index"):
        estimate_fragment_footprint_radius(tri, anchor_index=-1)


def test_adsorbate_only_single_call_forwards_counts_and_metadata() -> None:
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    counts = {"vertex": 0, "edge": 0, "facet": 0, "directional_fallback": 0}
    metadata: dict[str, str] = {}
    out = build_hierarchical_core_fragment_cluster(
        ads_def,
        default_rng(3),
        "**/*.db",
        [oh_template(), _shifted_oh(2.2)],
        None,
        max_placement_attempts=200,
        batch_site_counts=counts,
        placement_metadata=metadata,
    )
    assert out is not None
    site_type = metadata["site_type"]
    assert site_type in _SITE_TYPE_VOCABULARY
    assert metadata["site_types"].split(",") == get_tag(
        out, "adsorbate_site_types_json"
    )
    assert site_type == get_tag(out, "adsorbate_site_type")
    assert counts[site_type] == 1
    assert sum(counts.values()) == 1


def test_build_adsorbate_definition_runs_feasibility() -> None:
    over_cap = estimate_core_site_capacity(["Pt"], [oh_template()]) + 1
    with pytest.raises(SCGOValidationError, match="heuristic site capacity"):
        build_adsorbate_definition_from_inputs(
            system_type="gas_cluster_adsorbate",
            composition=["Pt"],
            adsorbates=[oh_template() for _ in range(over_cap)],
            context="test",
        )


def test_hierarchical_batch_zero_structures_and_retry_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """n_structures <= 0 returns [] immediately; retries emit diagnostics only on attempt 0."""
    import scgo.cluster_adsorbate.hierarchical as hier_mod

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    assert (
        build_hierarchical_core_fragment_cluster_batch(
            ads_def,
            default_rng(0),
            "__no_db__.db",
            [oh_template()],
            None,
            n_structures=0,
        )
        == []
    )

    emitted: list[bool] = []
    orig_create = hier_mod.create_initial_cluster

    def _spy_create(*args, **kwargs):
        emitted.append(bool(kwargs.get("emit_diagnostics", False)))
        return orig_create(*args, **kwargs)

    calls = {"n": 0}
    orig_place = hier_mod._place_fragments_on_core

    def _fail_first_place(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return orig_place(*args, **kwargs)

    monkeypatch.setattr(hier_mod, "create_initial_cluster", _spy_create)
    monkeypatch.setattr(hier_mod, "_place_fragments_on_core", _fail_first_place)
    out = build_hierarchical_core_fragment_cluster(
        ads_def,
        default_rng(1),
        "__no_db__.db",
        [oh_template()],
        None,
        max_placement_attempts=5,
        emit_diagnostics=True,
        verbosity=0,
    )
    assert out is not None
    assert len(emitted) >= 2
    assert emitted[0] is True
    assert all(flag is False for flag in emitted[1:])
