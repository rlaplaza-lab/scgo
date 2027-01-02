"""Strict CPU EMT end-to-end coverage for all six ``system_type`` values."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest
from ase import Atoms

from scgo.param_presets import get_testing_params, get_ts_search_params
from scgo.runner_api import run_go, run_go_ts
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.presets import (
    make_defected_graphite_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.system_types import SystemType, get_system_policy
from tests.constants import PT4_EMT_BARRIER_EV
from tests.helpers import (
    adsorbates_oh as _adsorbates_oh,
)
from tests.helpers import (
    assert_e2e_go_ts_summary,
    assert_e2e_minima_list,
    assert_supported_cluster_binding,
    expected_case_formula,
    make_pt111_surface_config,
)

SEED = 42


def _pt111_surface_config() -> SurfaceSystemConfig:
    return make_pt111_surface_config(
        size=(2, 2, 2),
        pbc=True,
        adsorption_height_min=1.0,
        adsorption_height_max=2.8,
        fix_all_slab_atoms=True,
        comparator_use_mic=False,
        max_placement_attempts=400,
    )


def _defected_graphite() -> SurfaceSystemConfig:
    return make_defected_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=1, n_vacancies=1, seed=0
    )


def _n_doped_graphite() -> SurfaceSystemConfig:
    return make_n_doped_graphite_surface_config(
        slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
    )


@dataclass(frozen=True)
class EmtE2eCase:
    system_type: SystemType
    mode: Literal["go", "go_ts"]
    composition: list[str]
    surface_config: SurfaceSystemConfig | None = None
    adsorbates: list[Atoms] | None = None
    expected_mobile_atoms: int = 0
    n_core_mobile: int | None = None
    adsorbate_fragment_lengths: list[int] | None = None
    expected_formula: str | None = None
    connectivity_factor: float | None = None
    ga_overrides: dict = field(default_factory=dict)
    ts_overrides: dict = field(default_factory=dict)
    tag_final_minima: bool = False
    expect_xyz_export: bool = False
    freeze_adsorbate_internal_geometry: bool = False
    check_supported_binding: bool = False
    require_ts_candidates: bool = False
    barrier_range: tuple[float, float] | None = None
    seed: int = SEED


EMT_E2E_CASES = [
    EmtE2eCase(
        system_type="gas_cluster",
        mode="go_ts",
        composition=["Pt", "Pt", "Pt", "Pt"],
        expected_mobile_atoms=4,
        expected_formula="Pt4",
        ga_overrides={
            "niter": 2,
            "population_size": 4,
            "niter_local_relaxation": 5,
        },
        ts_overrides={
            "neb_steps": 80,
            "max_pairs": 1,
            "neb_n_images": 5,
        },
        require_ts_candidates=True,
        barrier_range=PT4_EMT_BARRIER_EV,
    ),
    EmtE2eCase(
        system_type="surface_cluster",
        mode="go",
        composition=["Pt", "Pt"],
        surface_config=_pt111_surface_config(),
        expected_mobile_atoms=2,
        n_core_mobile=2,
        ga_overrides={
            "niter": 1,
            "population_size": 2,
            "offspring_fraction": 0.5,
            "niter_local_relaxation": 30,
            "batch_size": 2,
            "n_jobs_population_init": 1,
            "early_stopping_niter": 0,
        },
        check_supported_binding=True,
    ),
    EmtE2eCase(
        system_type="gas_cluster_adsorbate",
        mode="go",
        composition=["Pt", "Pt", "Pt"],
        adsorbates=_adsorbates_oh(n=1),
        expected_mobile_atoms=5,
        n_core_mobile=3,
        adsorbate_fragment_lengths=[2],
        # EMT poorly describes O-H covalent bonding; freeze adsorbate internal
        # geometry (matching sibling EMT adsorbate cases) while keeping default
        # CONNECTIVITY_FACTOR=1.2.
        freeze_adsorbate_internal_geometry=True,
        ga_overrides={"niter": 1, "population_size": 2, "niter_local_relaxation": 5},
        tag_final_minima=True,
        expect_xyz_export=True,
    ),
    EmtE2eCase(
        system_type="surface_cluster_adsorbate",
        mode="go",
        composition=["Pt", "Pt"],
        surface_config=_pt111_surface_config(),
        adsorbates=_adsorbates_oh(n=1),
        expected_mobile_atoms=4,
        n_core_mobile=2,
        adsorbate_fragment_lengths=[2],
        ga_overrides={
            "niter": 2,
            "population_size": 4,
            "niter_local_relaxation": 50,
            "batch_size": 2,
            "n_jobs_population_init": 1,
            "early_stopping_niter": 0,
        },
        freeze_adsorbate_internal_geometry=True,
        check_supported_binding=True,
    ),
    EmtE2eCase(
        system_type="surface",
        mode="go",
        composition=[],
        surface_config=_defected_graphite(),
        expected_mobile_atoms=0,
        n_core_mobile=0,
        ga_overrides={"niter": 1, "population_size": 4, "niter_local_relaxation": 5},
        seed=0,
    ),
    EmtE2eCase(
        system_type="surface_adsorbate",
        mode="go_ts",
        composition=[],
        surface_config=_n_doped_graphite(),
        adsorbates=_adsorbates_oh(n=1),
        expected_mobile_atoms=2,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2],
        expected_formula="HO",
        freeze_adsorbate_internal_geometry=True,
        ga_overrides={
            # EMT poorly describes the H-O bond and relaxes it apart during the
            # adsorbate-only GO; freezing the adsorbate internal geometry keeps
            # OH intact at default CONNECTIVITY_FACTOR=1.2.
            "niter": 2,
            "population_size": 8,
            "niter_local_relaxation": 10,
        },
        ts_overrides={
            "max_pairs": 1,
            "neb_steps": 15,
            "write_timing_json": False,
        },
        seed=0,
    ),
]


def _build_go_params(case: EmtE2eCase) -> dict:
    params: dict = dict(get_testing_params())
    if case.connectivity_factor is not None:
        params["connectivity_factor"] = case.connectivity_factor
    if case.tag_final_minima:
        params["tag_final_minima"] = True
    if case.freeze_adsorbate_internal_geometry:
        params["freeze_adsorbate_internal_geometry"] = True
    if case.surface_config is not None:
        params["surface_config"] = case.surface_config
    params["optimizer_params"]["ga"].update(case.ga_overrides)
    return params


def _build_ts_params(case: EmtE2eCase) -> dict:
    params = {
        **get_ts_search_params(
            system_type=case.system_type,
            surface_config=case.surface_config,
            calculator="EMT",
            calculator_kwargs={},
            seed=case.seed,
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
        "max_pairs": 1,
        "neb_steps": 50,
    }
    params.update(case.ts_overrides)
    if case.connectivity_factor is not None:
        params.setdefault("connectivity_factor", case.connectivity_factor)
    return params


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("case", EMT_E2E_CASES, ids=lambda c: c.system_type)
def test_run_go_e2e_system_type_matrix(tmp_path: Path, case: EmtE2eCase) -> None:
    """Public EMT ``run_go`` / ``run_go_ts`` for every ``system_type``."""
    output_dir = tmp_path / f"emt_{case.system_type}"
    go_params = _build_go_params(case)
    policy = get_system_policy(case.system_type)
    n_slab = len(case.surface_config.slab) if case.surface_config is not None else 0

    if case.mode == "go":
        minima = run_go(
            case.composition,
            params=go_params,
            seed=case.seed,
            verbosity=0,
            output_dir=str(output_dir),
            system_type=case.system_type,
            surface_config=case.surface_config,
            adsorbates=case.adsorbates,
        )
        best = assert_e2e_minima_list(
            minima,
            expected_n_atoms=n_slab + case.expected_mobile_atoms,
            output_dir=output_dir,
            expect_final_tag=case.tag_final_minima,
            expect_xyz_export=case.expect_xyz_export,
            system_type=case.system_type,
            surface_config=case.surface_config,
            n_core_mobile=case.n_core_mobile,
            adsorbates=case.adsorbates,
            adsorbate_fragment_lengths=case.adsorbate_fragment_lengths,
            connectivity_factor=case.connectivity_factor
            or go_params.get("connectivity_factor"),
            freeze_adsorbate_internal_geometry=case.freeze_adsorbate_internal_geometry,
        )
        if case.check_supported_binding and policy.needs_supported_deposit_validation:
            assert case.surface_config is not None
            assert_supported_cluster_binding(
                best,
                case.surface_config,
                n_core_mobile=case.n_core_mobile,
                adsorbate_fragment_lengths=case.adsorbate_fragment_lengths,
                connectivity_factor=case.connectivity_factor
                or go_params.get("connectivity_factor"),
            )
        return

    if case.mode == "go_ts":
        summary = run_go_ts(
            case.composition,
            go_params=go_params,
            ts_params=_build_ts_params(case),
            seed=case.seed,
            verbosity=0,
            output_dir=str(output_dir),
            system_type=case.system_type,
            surface_config=case.surface_config,
            adsorbates=case.adsorbates,
            log_summary=False,
        )
        assert_e2e_go_ts_summary(
            summary,
            expected_formula=expected_case_formula(case),
            expected_mobile_atoms=case.expected_mobile_atoms,
            output_dir=output_dir,
            system_type=case.system_type,
            surface_config=case.surface_config,
            n_core_mobile=case.n_core_mobile,
            adsorbates=case.adsorbates,
            adsorbate_fragment_lengths=case.adsorbate_fragment_lengths,
            connectivity_factor=case.connectivity_factor
            or go_params.get("connectivity_factor"),
            freeze_adsorbate_internal_geometry=case.freeze_adsorbate_internal_geometry,
            check_supported_binding=(
                case.check_supported_binding
                and policy.needs_supported_deposit_validation
            ),
            require_ts_candidates=case.require_ts_candidates,
            require_ts_success=False,
            barrier_range=case.barrier_range,
        )
        if case.require_ts_candidates:
            assert summary["ts_total_count"] >= 1
        return

    raise AssertionError(f"Unhandled e2e mode: {case.mode!r}")


@pytest.mark.slow
@pytest.mark.integration
def test_run_go_pt2_produces_tagged_minima(tmp_path: Path) -> None:
    """Gas GO tags final minima and exports XYZ (negative-control companion)."""
    params = get_testing_params()
    params["tag_final_minima"] = True
    output_dir = tmp_path / "pt2_go"
    minima = run_go(
        ["Pt", "Pt"],
        params=params,
        seed=SEED,
        verbosity=0,
        output_dir=str(output_dir),
        system_type="gas_cluster",
    )
    assert_e2e_minima_list(
        minima,
        expected_n_atoms=2,
        output_dir=output_dir,
        expect_final_tag=True,
        expect_xyz_export=True,
    )


@pytest.mark.slow
@pytest.mark.integration
def test_run_go_ts_h2_has_no_ts_pairs(tmp_path: Path) -> None:
    """H2 GO+TS finds no candidate pairs (negative control).

    EMT's H–H minimum sits past the default 1.2 covalent cutoff, so this
    case raises the factor the way the composition-isolation run does.
    """
    go_params = get_testing_params()
    go_params["connectivity_factor"] = 1.6
    go_params["optimizer_params"]["simple"].update(
        {"niter": 2, "niter_local_relaxation": 8}
    )
    ts_params = {
        **get_ts_search_params(
            system_type="gas_cluster",
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
        "max_pairs": 3,
        "neb_steps": 200,
    }
    summary = run_go_ts(
        ["H", "H"],
        go_params=go_params,
        ts_params=ts_params,
        seed=SEED,
        verbosity=0,
        output_dir=str(tmp_path / "h2_go_ts"),
        system_type="gas_cluster",
        log_summary=False,
    )
    assert_e2e_go_ts_summary(
        summary,
        expected_formula="H2",
        expected_mobile_atoms=2,
        output_dir=tmp_path / "h2_go_ts",
        expect_zero_ts=True,
    )


@pytest.mark.slow
@pytest.mark.integration
def test_run_go_and_ts_campaigns_with_bh_and_simple_e2e(tmp_path: Path) -> None:
    """Public ``run_go_campaign`` + ``run_ts_campaign`` across simple (Pt2) and BH (Pt3)."""
    from scgo.runner_api import run_go_campaign, run_ts_campaign

    params = get_testing_params()
    params["tag_final_minima"] = True
    params["optimizer_params"]["simple"].update(
        {"niter": 1, "niter_local_relaxation": 10}
    )
    params["optimizer_params"]["bh"].update({"niter": 3, "niter_local_relaxation": 15})
    out_dir = tmp_path / "campaign"

    go_res = run_go_campaign(
        ["Pt2", "Pt3"],
        params=params,
        seed=SEED,
        verbosity=0,
        output_dir=out_dir,
        system_type="gas_cluster",
    )
    assert set(go_res) == {"Pt2", "Pt3"}
    assert len(go_res["Pt2"]) >= 1 and len(go_res["Pt3"]) >= 1

    ts_params = {
        **get_ts_search_params(
            system_type="gas_cluster", calculator="EMT", calculator_kwargs={}
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
        "max_pairs": 1,
        "neb_steps": 40,
        "neb_n_images": 3,
    }
    ts_res = run_ts_campaign(
        ["Pt2", "Pt3"],
        ts_params=ts_params,
        seed=SEED,
        verbosity=0,
        output_dir=out_dir,
        system_type="gas_cluster",
    )
    assert set(ts_res) == {"Pt2", "Pt3"}
    assert (out_dir / "Pt3_ts_results" / "ts_network_metadata.json").is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_run_go_and_ts_two_pass_resume_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real two-pass ``run_go(..., clean=False)`` GA resume and NEB checkpoint resume (0 force calls)."""
    from scgo.database import get_connection
    from scgo.runner_api import run_ts_search
    from scgo.ts_search import transition_state as ts_mod

    out_dir = tmp_path / "resume_e2e"
    params = get_testing_params()
    params["tag_final_minima"] = True
    params["optimizer_params"]["ga"].update(
        {
            "niter": 1,
            "population_size": 4,
            "niter_local_relaxation": 15,
            "early_stopping_niter": 0,
            "previous_search_glob": str(out_dir / "**" / "*.db"),
        }
    )
    minima_1 = run_go(
        ["Pt"] * 4,
        params=params,
        seed=SEED,
        verbosity=0,
        output_dir=out_dir,
        system_type="gas_cluster",
        run_id="run_resume_01",
    )
    assert len(minima_1) >= 1
    db_file = out_dir / "Pt4_searches" / "run_resume_01" / "ga_go.db"
    with get_connection(db_file) as da:
        rows_pass1 = len(da.get_all_relaxed_candidates())

    params["optimizer_params"]["ga"]["niter"] = 2
    minima_2 = run_go(
        ["Pt"] * 4,
        params=params,
        seed=SEED,
        verbosity=0,
        output_dir=out_dir,
        system_type="gas_cluster",
        run_id="run_resume_01",
        clean=False,
    )
    assert len(minima_2) >= 1
    with get_connection(db_file) as da:
        rows_pass2 = len(da.get_all_relaxed_candidates())
    assert rows_pass2 > rows_pass1

    ts_params = {
        **get_ts_search_params(
            system_type="gas_cluster", calculator="EMT", calculator_kwargs={}
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
        "max_pairs": 1,
        "neb_steps": 60,
        "neb_n_images": 3,
        "require_first_order_saddle": False,
    }
    ts_pass1 = run_ts_search(
        ["Pt"] * 4,
        ts_params=ts_params,
        seed=SEED,
        verbosity=0,
        run_id="run_resume_01",
        output_dir=out_dir,
        system_type="gas_cluster",
    )
    if ts_pass1:
        neb_calls = {"n": 0}
        orig_find_ts = ts_mod.find_transition_state

        def _count_find_ts(*args: object, **kwargs: object) -> object:
            neb_calls["n"] += 1
            return orig_find_ts(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(ts_mod, "find_transition_state", _count_find_ts)
        ts_pass2 = run_ts_search(
            ["Pt"] * 4,
            ts_params=ts_params,
            seed=SEED,
            verbosity=0,
            run_id="run_resume_01",
            output_dir=out_dir,
            system_type="gas_cluster",
        )
        assert len(ts_pass2) == len(ts_pass1)
        if ts_pass1[0]["status"] == "success":
            assert neb_calls["n"] == 0
            assert ts_pass2[0].get("resumed") is True


@pytest.mark.slow
@pytest.mark.integration
def test_run_go_advanced_modes_e2e(tmp_path: Path) -> None:
    """Real EMT ``run_go`` across target modes, soft PG, alloys, graphene/fcc211, fitness strategies, and CO+OH."""
    from ase.build import fcc211

    from scgo.surface.presets import make_graphene_surface_config
    from tests.helpers import build_pt111_slab

    def _ga_params(out: Path, **top_overrides: object) -> dict[str, object]:
        p: dict[str, object] = dict(get_testing_params())
        p["tag_final_minima"] = True
        opt_params = p["optimizer_params"]
        assert isinstance(opt_params, dict)
        opt_params["ga"].update(
            {
                "niter": 1,
                "population_size": 4,
                "niter_local_relaxation": 15,
                "early_stopping_niter": 0,
                "previous_search_glob": str(out / "**" / "*.db"),
            }
        )
        p.update(top_overrides)
        return p

    # 1. go_target_mode: adsorbate_repositioning (frozen core) & nanoparticle_restructuring.
    for target_mode, freeze_core in (
        ("adsorbate_repositioning", True),
        ("nanoparticle_restructuring", False),
    ):
        d = tmp_path / f"target_{target_mode}"
        mins = run_go(
            ["Pt"] * 3,
            params=_ga_params(
                d,
                go_target_mode=target_mode,
                freeze_core_geometry=freeze_core,
                freeze_adsorbate_internal_geometry=True,
                connectivity_factor=1.5,
            ),
            seed=SEED,
            verbosity=0,
            output_dir=d,
            system_type="gas_cluster_adsorbate",
            adsorbates=_adsorbates_oh(n=1),
        )
        assert_e2e_minima_list(mins, expected_n_atoms=5, output_dir=d)

    # 2. Soft point-group symmetry on surface_cluster (Pt3 / Pt(111), Cs).
    d_pg = tmp_path / "soft_pg"
    pt_cfg = _pt111_surface_config()
    mins_pg = run_go(
        ["Pt"] * 3,
        params=_ga_params(d_pg, target_point_group="Cs", symmetry_tol=0.15),
        seed=SEED,
        verbosity=0,
        output_dir=d_pg,
        system_type="surface_cluster",
        surface_config=pt_cfg,
    )
    assert_e2e_minima_list(
        mins_pg, expected_n_atoms=len(pt_cfg.slab) + 3, output_dir=d_pg
    )

    # 3. Unconstrained multimetallic cluster (Cu2Pt2) + alloy slab search (CuPd(111) surface).
    d_alloy = tmp_path / "alloy_cluster"
    mins_alloy = run_go(
        ["Cu", "Cu", "Pt", "Pt"],
        params=_ga_params(d_alloy),
        seed=SEED,
        verbosity=0,
        output_dir=d_alloy,
        system_type="gas_cluster",
    )
    assert_e2e_minima_list(mins_alloy, expected_n_atoms=4, output_dir=d_alloy)

    alloy_slab = build_pt111_slab((2, 2, 2), vacuum=7.0, orthogonal=True)
    syms = alloy_slab.get_chemical_symbols()
    for i in range(len(syms)):
        syms[i] = "Cu" if i % 2 == 0 else "Pd"
    alloy_slab.set_chemical_symbols(syms)
    alloy_cfg = SurfaceSystemConfig(
        slab=alloy_slab,
        name="cupd111",
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        comparator_use_mic=True,
    )
    d_aslab = tmp_path / "alloy_slab"
    mins_aslab = run_go(
        [],
        params=_ga_params(d_aslab),
        seed=SEED,
        verbosity=0,
        output_dir=d_aslab,
        system_type="surface",
        surface_config=alloy_cfg,
    )
    assert_e2e_minima_list(
        mins_aslab, expected_n_atoms=len(alloy_slab), output_dir=d_aslab
    )

    # 4. Graphene monolayer + stepped fcc211 surface_cluster.
    d_gr = tmp_path / "graphene_mono"
    gr_cfg = make_graphene_surface_config(nx=2, ny=2, structure_connectivity_factor=1.8)
    mins_gr = run_go(
        ["Pt", "Pt"],
        params=_ga_params(d_gr, connectivity_factor=1.8),
        seed=SEED,
        verbosity=0,
        output_dir=d_gr,
        system_type="surface_cluster",
        surface_config=gr_cfg,
    )
    assert_e2e_minima_list(
        mins_gr, expected_n_atoms=len(gr_cfg.slab) + 2, output_dir=d_gr
    )

    stepped = fcc211("Pt", size=(3, 2, 3), vacuum=7.0)
    stepped.pbc = (True, True, False)
    stepped_cfg = SurfaceSystemConfig(
        slab=stepped,
        name="pt211_stepped",
        fix_all_slab_atoms=True,
        structure_connectivity_factor=1.5,
    )
    d_step = tmp_path / "stepped_211"
    mins_step = run_go(
        ["Pt", "Pt"],
        params=_ga_params(d_step, connectivity_factor=1.5),
        seed=SEED,
        verbosity=0,
        output_dir=d_step,
        system_type="surface_cluster",
        surface_config=stepped_cfg,
    )
    assert_e2e_minima_list(
        mins_step, expected_n_atoms=len(stepped) + 2, output_dir=d_step
    )

    # 5. Fitness strategies ("high_energy", then "diversity" referencing its Pt4 DB) on real ga_go.
    from tests.helpers import assert_minima_structurally_valid

    d_he = tmp_path / "fitness_high_energy"
    mins_he = run_go(
        ["Pt"] * 4,
        params=_ga_params(d_he, fitness_strategy="high_energy"),
        seed=SEED,
        verbosity=0,
        output_dir=d_he,
        system_type="gas_cluster",
    )
    assert_minima_structurally_valid(mins_he, expected_n_atoms=4)
    he_energies = [float(e) for e, _ in mins_he]
    assert he_energies == sorted(he_energies, reverse=True)

    d_div = tmp_path / "fitness_diversity"
    mins_div = run_go(
        ["Pt"] * 4,
        params=_ga_params(
            d_div,
            fitness_strategy="diversity",
            diversity_reference_db=str(d_he / "**" / "*.db"),
        ),
        seed=SEED,
        verbosity=0,
        output_dir=d_div,
        system_type="gas_cluster",
    )
    assert_minima_structurally_valid(mins_div, expected_n_atoms=4)

    # 6. Heterogeneous multi-fragment adsorbate (CO + OH on Pt3).
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    d_het = tmp_path / "het_co_oh"
    mins_het = run_go(
        ["Pt"] * 3,
        params=_ga_params(
            d_het,
            freeze_adsorbate_internal_geometry=True,
            connectivity_factor=1.6,
        ),
        seed=SEED,
        verbosity=0,
        output_dir=d_het,
        system_type="gas_cluster_adsorbate",
        adsorbates=[co, oh],
    )
    assert_e2e_minima_list(
        mins_het,
        expected_n_atoms=7,
        output_dir=d_het,
        adsorbates=[co, oh],
        adsorbate_fragment_lengths=[2, 2],
        freeze_adsorbate_internal_geometry=True,
    )
