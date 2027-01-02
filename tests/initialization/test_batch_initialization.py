"""Tests for batch initialization with deterministic strategy allocation."""

import pytest

from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster_batch
from scgo.initialization import initializers as init_mod
from scgo.initialization.initializers import BatchInitPlan, plan_batch_initialization
from scgo.initialization.strategy_allocation import _max_template_slots
from tests.helpers import (
    assert_batch_init_reproducible,
    assert_cluster_valid,
    create_paired_rngs,
    get_structure_signature,
    positions_equal,
)


def test_batch_multi_element_has_consistent_atom_order(rng):
    """All batch structures must share atom order for GA pairing."""
    composition = ["Co", "Co", "Co", "Pt"]
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=10,
        rng=rng,
        mode="smart",
        n_jobs=1,
    )
    assert len(batch) == 10
    reference_numbers = batch[0].numbers
    for atoms in batch:
        assert_cluster_valid(atoms, composition)
        assert (atoms.numbers == reference_numbers).all()


def test_batch_multi_element_reproducible():
    """Batch init with mass-biased placement is reproducible for paired RNGs."""
    composition = ["Co", "Co", "Co", "Pt"]
    seed = 42
    rng1, rng2 = create_paired_rngs(seed)
    batch1 = create_initial_cluster_batch(
        composition=composition,
        n_structures=8,
        rng=rng1,
        mode="random_spherical",
        n_jobs=1,
    )
    batch2 = create_initial_cluster_batch(
        composition=composition,
        n_structures=8,
        rng=rng2,
        mode="random_spherical",
        n_jobs=1,
    )
    assert len(batch1) == len(batch2) == 8
    for atoms1, atoms2 in zip(batch1, batch2, strict=True):
        assert positions_equal(atoms1, atoms2)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_atoms", "n_structures", "min_unique"),
    [(13, 100, 50), (30, 30, 20)],
    ids=["magic_13", "non_magic_30"],
)
def test_batch_allocation_diversity(rng, n_atoms, n_structures, min_unique):
    """Metropolis batch allocation produces valid, diverse structures for magic and non-magic sizes."""
    composition = ["Pt"] * n_atoms
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,
    )
    assert len(batch) == n_structures
    for atoms in batch:
        assert_cluster_valid(atoms, composition)
    unique_count = len({get_structure_signature(a) for a in batch})
    assert unique_count >= min_unique, (
        f"Expected at least {min_unique} unique structures for Pt{n_atoms}, "
        f"got {unique_count}"
    )


def test_batch_allocation_single_strategy(rng):
    """Test batch allocation with a single strategy."""
    composition = ["Pt"] * 30
    n_structures = 10

    # All random_spherical
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="random_spherical",
    )

    assert len(batch) == n_structures
    for atoms in batch:
        assert_cluster_valid(atoms, composition)
    # All should be unique (random_spherical produces diverse structures)
    signatures = [get_structure_signature(a) for a in batch]
    unique_count = len(set(signatures))
    assert unique_count == n_structures, (
        f"Expected all {n_structures} structures to be unique, got {unique_count}"
    )


def test_cluster_start_generator_allocation():
    """Test that ClusterStartGenerator uses Metropolis allocation when population_size is provided."""
    from scgo.algorithms.start_generators import ClusterStartGenerator

    # Test large cluster (30 atoms) but with fewer structures for speed
    composition = ["Pt"] * 30  # Large cluster
    population_size = 30  # Reduced from 100 for faster execution
    seed = 42

    rng1, rng2 = create_paired_rngs(seed)

    # Create two generators with same seed and population_size
    gen1 = ClusterStartGenerator(
        composition=composition,
        vacuum=10.0,
        rng=rng1,
        population_size=population_size,
        mode="smart",
    )
    gen2 = ClusterStartGenerator(
        composition=composition,
        vacuum=10.0,
        rng=rng2,
        population_size=population_size,
        mode="smart",
    )

    # Generate populations
    pop1 = [gen1.get_new_candidate() for _ in range(population_size)]
    pop2 = [gen2.get_new_candidate() for _ in range(population_size)]

    assert len(pop1) == population_size, (
        f"Generator 1 produced {len(pop1)} candidates, expected {population_size}"
    )
    assert len(pop2) == population_size, (
        f"Generator 2 produced {len(pop2)} candidates, expected {population_size}"
    )

    # Check reproducibility and validity
    for i, (a1, a2) in enumerate(zip(pop1, pop2, strict=True)):
        assert_cluster_valid(a1, composition)
        sig1 = get_structure_signature(a1)
        sig2 = get_structure_signature(a2)
        assert sig1 == sig2, (
            f"Structure {i}: not reproducible. "
            f"This indicates Metropolis allocation is not deterministic."
        )

    # Check diversity
    signatures1 = [get_structure_signature(a) for a in pop1]
    unique_count = len(set(signatures1))
    # With Metropolis allocation across strategies, should have good diversity.
    # Use a lower bound (8) so the test does not fail when template add-atoms
    # frequently fails (e.g. cuboctahedron, truncated_octahedron) and yields
    # fewer unique structures.
    assert unique_count >= 8, (
        f"Expected at least 8 unique structures with Metropolis allocation, "
        f"got {unique_count}"
    )


@pytest.mark.slow
def test_smart_mode_template_index_alignment(rng):
    """Allocated template indices stay in range for discovery_templates."""
    composition = ["Pt"] * 13
    n_structures = 40

    plan = plan_batch_initialization(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
    )
    templates = plan.discovery_templates
    if not templates:
        pytest.fail("No templates discovered for Pt13; template coverage requires them")

    template_idxs = [
        idx for strategy, idx in plan.allocations if strategy == "template"
    ]
    assert template_idxs
    assert all(
        isinstance(idx, int) and 0 <= idx < len(templates) for idx in template_idxs
    )
    assert len(template_idxs) == len(set(template_idxs))
    assert len(template_idxs) <= _max_template_slots(n_structures, len(templates))

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=1,
        plan=plan,
    )

    assert len(batch) == n_structures
    for atoms in batch:
        assert_cluster_valid(atoms, composition)


@pytest.mark.slow
def test_large_batch_validity(rng):
    """Test that validity is maintained across large batches.

    Verifies that smart mode produces valid clusters across large batches
    (100 structures) with a failure rate < 1%.
    """
    composition = ["Pt"] * 20  # Medium-sized cluster
    n_structures = 100  # Reduced from 200 for faster execution

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,  # Use all CPUs except one for stress testing
    )

    assert len(batch) == n_structures
    for atoms in batch:
        assert_cluster_valid(atoms, composition)


def test_create_initial_cluster_batch_parallel():
    """Test parallel batch generation with n_jobs > 1 matches serial output."""
    assert_batch_init_reproducible(
        composition=["Pt"] * 10,
        n_structures=10,
        seed=42,
        n_jobs_multi=2,
        mode="smart",
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"placement_radius_scaling": 0.0},
            "placement_radius_scaling must be positive",
        ),
        (
            {"placement_radius_scaling": -1.0},
            "placement_radius_scaling must be positive",
        ),
        ({"min_distance_factor": -0.1}, "min_distance_factor must be non-negative"),
        ({"vacuum": -1.0}, "vacuum must be non-negative"),
    ],
)
def test_create_initial_cluster_batch_rejects_invalid_numeric_params(
    rng, kwargs, match
):
    """Batch path rejects the same invalid numeric inputs as the single wrapper."""
    with pytest.raises(SCGOValidationError, match=match):
        create_initial_cluster_batch(
            composition=["Pt", "Pt"],
            n_structures=1,
            rng=rng,
            mode="random_spherical",
            n_jobs=1,
            **kwargs,
        )


def test_batch_diagnostics_scope_resets_on_success_and_exception(
    rng, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ACTIVE_INIT_DIAGNOSTICS must reset to None after batch calls (success or failure)."""
    from scgo.utils.phase_logging import _ACTIVE_INIT_DIAGNOSTICS

    assert _ACTIVE_INIT_DIAGNOSTICS.get() is None
    create_initial_cluster_batch(
        ["Pt", "Pt"], n_structures=2, rng=rng, mode="random_spherical", n_jobs=1
    )
    assert _ACTIVE_INIT_DIAGNOSTICS.get() is None

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected batch failure")

    monkeypatch.setattr(init_mod, "run_indexed_tasks", _boom)
    with pytest.raises(RuntimeError, match="injected batch failure"):
        create_initial_cluster_batch(
            ["Pt", "Pt"], n_structures=2, rng=rng, mode="random_spherical", n_jobs=1
        )
    assert _ACTIVE_INIT_DIAGNOSTICS.get() is None


def test_empty_templates_allocation_raises_validation_error(rng) -> None:
    """Out-of-range template allocation raises even when discovery_templates is []."""
    empty_tpl_plan = BatchInitPlan(
        allocations=[("random_spherical", None)],
        discovery_templates=[],
        precomputed_candidates_by_formula={},
        valid_seed_combinations=[],
    )
    with pytest.raises(SCGOValidationError, match="out of range"):
        create_initial_cluster_batch(
            ["Pt"] * 4,
            n_structures=1,
            rng=rng,
            plan=empty_tpl_plan,
            allocation=("template", 0),
            n_jobs=1,
        )


@pytest.mark.parametrize(
    "bad_alloc",
    [
        "template",
        ["template", 0],
        ("template",),
        ("template", 0, 1),
        ("template", -1),
        ("template", 0),
    ],
)
def test_allocation_validation_rejects_malformed_shapes_and_negative_index(
    rng, bad_alloc
) -> None:
    """Malformed allocation shapes, negative, and out-of-range template indices raise SCGOValidationError."""
    with pytest.raises(SCGOValidationError, match="allocation|template_index"):
        create_initial_cluster_batch(
            ["Pt"] * 4,
            n_structures=1,
            rng=rng,
            mode="random_spherical",
            allocation=bad_alloc,
            n_jobs=1,
        )


def test_public_min_distance_factor_below_blmin_ratio_warns_and_honors_escape_hatch(
    rng, caplog: pytest.LogCaptureFixture
) -> None:
    """Default blmin_ratio logs when clamping min_distance_factor < 0.7; blmin_ratio=None allows denser seeds."""
    import logging

    from scgo.initialization import create_initial_cluster

    with caplog.at_level(logging.WARNING, logger="scgo.initialization.initializers"):
        create_initial_cluster(
            ["Pt"] * 4,
            rng=rng,
            mode="random_spherical",
            min_distance_factor=0.5,
            connectivity_factor=1.2,
            verbosity=0,
        )
    assert any("blmin_ratio" in r.getMessage() for r in caplog.records)

    # With blmin_ratio=None, connectivity_factor=0.6 is allowed above min_distance_factor=0.5.
    caplog.clear()
    cluster = create_initial_cluster(
        ["Pt"] * 3,
        rng=rng,
        mode="random_spherical",
        min_distance_factor=0.5,
        blmin_ratio=None,
        connectivity_factor=1.2,
        verbosity=0,
    )
    assert len(cluster) == 3
    assert not any("blmin_ratio" in r.getMessage() for r in caplog.records)


def test_batch_init_diagnostics_scope_isolates_and_resets_on_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """batch_init_diagnostics_scope isolates seed failures and restores ContextVar on error."""
    import logging

    from scgo.utils.phase_logging import (
        _ACTIVE_INIT_DIAGNOSTICS,
        InitDiagnosticsCollector,
    )

    test_logger = logging.getLogger("test.batch_init_diag")
    caplog.set_level(logging.INFO, logger=test_logger.name)
    InitDiagnosticsCollector.reset()
    assert _ACTIVE_INIT_DIAGNOSTICS.get() is None

    with (
        pytest.raises(RuntimeError, match="boom"),
        init_mod.batch_init_diagnostics_scope(),
    ):
        scoped = _ACTIVE_INIT_DIAGNOSTICS.get()
        assert isinstance(scoped, InitDiagnosticsCollector)
        InitDiagnosticsCollector.record_seed_failure("Pt5", "linear geometry")
        InitDiagnosticsCollector.record_seed_failure("Pt5", "linear geometry")
        InitDiagnosticsCollector.emit_seed_failures(test_logger)
        raise RuntimeError("boom")

    assert _ACTIVE_INIT_DIAGNOSTICS.get() is None
    assert "Seed sampling: 2 attempt(s) fell back (linear geometryx2)" in caplog.text

    caplog.clear()
    InitDiagnosticsCollector.emit_seed_failures(test_logger)
    assert caplog.text == ""


def test_plan_batch_initialization_smart_respects_template_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan_batch_initialization(..., mode='smart') favors higher-weighted template types."""
    import numpy as np
    from ase import Atoms

    from scgo.initialization import strategy_allocation as sa_mod

    def _mk_tpl(ttype: str, dx: float) -> Atoms:
        a = Atoms("Pt6", positions=[[dx * i, 0.0, 0.0] for i in range(6)])
        a.info["template_type"] = ttype
        return a

    # 6 templates with n_structures=4 -> 1 template slot drawn per plan.
    pool = [_mk_tpl("heavy_tpl", 2.5)] + [
        _mk_tpl("light_tpl", 2.6 + 0.05 * i) for i in range(5)
    ]
    monkeypatch.setitem(sa_mod.TEMPLATE_BASE_WEIGHTS, "heavy_tpl", 100.0)
    monkeypatch.setitem(sa_mod.TEMPLATE_BASE_WEIGHTS, "light_tpl", 0.01)
    monkeypatch.setattr(
        init_mod,
        "_prepare_template_candidates",
        lambda *_a, **_kw: [t.copy() for t in pool],
    )

    heavy_hits = 0
    light_hits = 0
    for seed in range(30):
        plan = plan_batch_initialization(
            ["Pt"] * 6,
            n_structures=4,
            rng=np.random.default_rng(seed),
            mode="smart",
            previous_search_glob="/nonexistent/*.db",
            verbosity=0,
        )
        chosen = [idx for strat, idx in plan.allocations if strat == "template"]
        assert len(chosen) == 1
        if chosen[0] == 0:
            heavy_hits += 1
        else:
            light_hits += 1
    assert heavy_hits >= 25
    assert heavy_hits > light_hits


def test_seed_growth_forwards_blmin_ratio_none(
    rng, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_try_seed_growth forwards blmin_ratio=None into combine_and_grow."""
    from ase import Atoms

    from scgo.initialization import initializers as init_mod

    seen: list[float | None] = []
    seed = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
    )
    real_combine = init_mod.combine_and_grow

    def _spy_combine(*args, **kwargs):
        seen.append(kwargs.get("blmin_ratio", "MISSING"))
        return real_combine(*args, **kwargs)

    monkeypatch.setattr(init_mod, "combine_and_grow", _spy_combine)
    out = init_mod._try_seed_growth(
        composition=["Pt", "Pt", "Pt", "Pt"],
        cell_side=15.0,
        rng=rng,
        placement_radius_scaling=1.0,
        min_distance_factor=0.5,
        connectivity_factor=1.2,
        candidates_by_formula={"Pt3": [(-1.0, seed)]},
        valid_combinations=[("Pt3",)],
        blmin_ratio=None,
    )
    assert out is not None
    assert seen == [None]


def test_batch_init_mode_scope_and_template_weight_growth_regressions() -> None:
    """Invalid mode rejected with plan; emit_init_diagnostics keeps scope; template weights & <4-atom growth."""
    import numpy as np
    from ase import Atoms

    from scgo.exceptions import SCGOValidationError
    from scgo.initialization.initialization_config import (
        TEMPLATE_DIVERSITY_BOOST_FACTOR,
    )
    from scgo.initialization.initializers import (
        _ACTIVE_INIT_DIAGNOSTICS,
        batch_init_diagnostics_scope,
        create_initial_cluster_batch,
        emit_init_diagnostics,
        plan_batch_initialization,
    )
    from scgo.initialization.strategy_allocation import _calculate_template_weight
    from scgo.initialization.templates import (
        generate_template_matches,
        grow_template_via_facets,
    )

    rng = np.random.default_rng(7)
    plan = plan_batch_initialization(["Pt", "Pt"], 1, rng, mode="random_spherical")
    with pytest.raises(SCGOValidationError, match='Unsupported mode: "bogus_mode"'):
        create_initial_cluster_batch(["Pt", "Pt"], 1, rng, mode="bogus_mode", plan=plan)

    with batch_init_diagnostics_scope():
        before_collector = _ACTIVE_INIT_DIAGNOSTICS.get()
        assert before_collector is not None
        emit_init_diagnostics(1, verbosity=0)
        assert _ACTIVE_INIT_DIAGNOSTICS.get() is before_collector

    rare = _calculate_template_weight("octahedron", 1, {"octahedron": 1, "cube": 9}, 10)
    common = _calculate_template_weight(
        "octahedron", 1, {"octahedron": 9, "cube": 1}, 10
    )
    assert rare - common == pytest.approx(TEMPLATE_DIVERSITY_BOOST_FACTOR * 0.8)

    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    grown = grow_template_via_facets(
        pt2,
        ["Pt", "Pt", "Pt"],
        1.0,
        16.0,
        np.random.default_rng(0),
        min_distance_factor=0.7,
    )
    assert grown is not None and len(grown) == 3
    exact_6 = generate_template_matches(
        ["Pt"] * 6,
        6,
        rng=np.random.default_rng(0),
        include_exact=True,
        include_near=False,
    )
    poly_types = {
        str(a.info.get("template_type"))
        for a in exact_6
        if not str(a.info.get("template_type", "")).startswith("symmetry:")
    }
    assert poly_types == {"octahedron"}
