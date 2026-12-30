"""Direct unit tests for shared search-context helpers in ``scgo.algorithms.search_context``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from scgo.algorithms.search_context import (
    bootstrap_unrelaxed_seed_candidate,
    build_comparator_and_diversity,
    emit_search_timing,
    is_failed_relaxation,
    kill_candidate_if_present,
    open_search_db,
    resolve_surface_search_partition,
    validate_and_resolve_run_context,
)
from scgo.constants import PENALTY_ENERGY
from scgo.exceptions import SCGOValidationError
from scgo.utils.logging import get_logger
from tests.helpers import make_pt111_surface_config


def test_validate_and_resolve_run_context_and_surface_partition() -> None:
    """validate_and_resolve_run_context and resolve_surface_search_partition resolve/reject cleanly."""
    ctx = validate_and_resolve_run_context(
        system_type="gas_cluster",
        surface_config=None,
        connectivity_factor=None,
        cluster_adsorbate_config=None,
        fitness_strategy="low_energy",
        diversity_update_interval=5,
    )
    assert ctx.policy.uses_surface is False
    assert ctx.system_type == "gas_cluster"

    with pytest.raises(SCGOValidationError, match="surface_config"):
        validate_and_resolve_run_context(
            system_type="surface_cluster",
            surface_config=None,
            connectivity_factor=None,
            cluster_adsorbate_config=None,
            fitness_strategy="low_energy",
            diversity_update_interval=5,
        )

    cfg = make_pt111_surface_config()
    surf_ctx = validate_and_resolve_run_context(
        system_type="surface_cluster",
        surface_config=cfg,
        connectivity_factor=None,
        cluster_adsorbate_config=None,
        fitness_strategy="low_energy",
        diversity_update_interval=5,
    )
    plan = resolve_surface_search_partition(
        system_type="surface_cluster",
        policy=surf_ctx.policy,
        surface_config=cfg,
        composition=["Pt", "Pt"],
        adsorbate_definition=None,
    )
    assert plan.n_slab == len(cfg.slab)
    assert plan.search_composition == ["Pt", "Pt"]


def test_comparator_db_timing_and_candidate_lifecycle_helpers(tmp_path: Path) -> None:
    """Cover build_comparator_and_diversity, open_search_db, emit_search_timing, failure/bootstrap helpers."""
    template = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    comp, scorer = build_comparator_and_diversity(
        atoms=template,
        system_type="gas_cluster",
        surface_config=None,
        adsorbate_definition=None,
        comparator_tol=0.05,
        comparator_pair_cor_max="auto",
        comparator_n_top=None,
        n_top_default=2,
        mobile_composition=["Pt", "Pt"],
        comparator_component_weights=None,
        comparator_cross_weight=0.5,
        fitness_strategy="low_energy",
        diversity_reference_db=None,
        diversity_max_references=10,
        output_dir=str(tmp_path),
        logger=get_logger("test.search_context"),
        verbosity=0,
    )
    assert comp is not None and scorer is None

    assert is_failed_relaxation(PENALTY_ENERGY, template) is True
    assert is_failed_relaxation(float("nan"), template) is True
    assert is_failed_relaxation(-4.2, template) is False

    from scgo.database.helpers import setup_database

    db_path = tmp_path / "ctx.db"
    da_raw = setup_database(
        str(tmp_path),
        "ctx.db",
        template,
        remove_existing=True,
        run_id="run_ctx",
    )
    with open_search_db(da_raw) as da:
        assert db_path.is_file()
        seed = template.copy()
        cand = bootstrap_unrelaxed_seed_candidate(
            da, seed, db_preexisted=False, run_id="run_ctx"
        )
        assert da.get_number_of_unrelaxed_candidates() == 1
        kill_candidate_if_present(da, cand)
        assert da.c.count(gaid=int(cand.info["confid"]), extinct=1) == 1

    collector: list[dict] = []
    emit_search_timing(
        backend="ase",
        kind="ga",
        profile_t0=0.0,
        profile_timings={"relax_s": 0.2},
        extra_payload={"created": 2},
        output_dir=str(tmp_path),
        timing_output_dir=None,
        write_timing_json=True,
        timing_collector=collector,
        log=get_logger("test.search_context"),
        verbosity=0,
    )
    timing_path = tmp_path / "timing.json"
    assert timing_path.is_file()
    assert len(collector) == 1
    data = json.loads(timing_path.read_text(encoding="utf-8"))
    assert data["backend"] == "ase"
    assert data["created"] == 2
    assert np.isclose(data["timings_s"]["relax_s"], 0.2)
