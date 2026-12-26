"""Symmetry-aware random initialization via Wyckoff plans / SubgroupAssembly."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.initialization.geometry_helpers import validate_cluster
from scgo.initialization.initializers import create_initial_cluster
from scgo.initialization.random_spherical import random_spherical
from scgo.minima_search.core import _create_gas_cluster_adsorbate_initial_atoms
from scgo.symmetry import assembly as assembly_mod
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.assembly import (
    build_symmetric_cluster,
    check_composition_compatible_with_point_group,
)
from scgo.symmetry.policy import contains_required_point_group
from scgo.system_types.composition import AdsorbateDefinition
from tests.helpers import water_c2v_atoms
from tests.symmetry_fixtures import (
    SYMMETRY_CLUSTER_CASES,
    SYMMETRY_INIT_DIVERSITY_CASES,
    SYMMETRY_INIT_MEAN_RMSD_MIN,
    SYMMETRY_INIT_PAIR_FRACTION_MIN,
    SYMMETRY_LARGE_CASES,
    SYMMETRY_PACKING_CASES,
    SYMMETRY_TEST_TOL,
    SymmetryClusterCase,
    build_case_cluster,
    case_ids,
    cell_side_for_composition,
    composition_list,
    pairwise_kabsch_rmsd,
)

pytestmark = pytest.mark.requires_molsymm


def _validate_assembled(atoms: Atoms, composition: list[str]) -> bool:
    try:
        validate_cluster(
            atoms,
            composition=composition,
            sort_atoms=False,
            raise_on_failure=True,
            source="symmetry_matrix",
        )
    except SCGOValidationError:
        return False
    return True


def test_incompatible_atom_count_fails_fast() -> None:
    check_composition_compatible_with_point_group(3, "C2v")
    with pytest.raises(
        SCGOValidationError, match="Single-atom clusters cannot have point group"
    ):
        check_composition_compatible_with_point_group(1, "Td")
    with pytest.raises(
        SCGOValidationError, match="Single-atom clusters cannot have point group"
    ):
        check_composition_compatible_with_point_group(1, "C2")
    check_composition_compatible_with_point_group(1, "Kh")
    check_composition_compatible_with_point_group(1, "C1")


def test_impossible_oh_multiplicity_fails_build(rng: Generator) -> None:
    """5 Pt atoms cannot occupy Oh orbits; assembly must raise, not return C1."""
    with pytest.raises(
        SCGOValidationError, match="Failed to assemble a valid 'Oh' cluster"
    ):
        build_symmetric_cluster(
            ["Pt"] * 5,
            "Oh",
            rng,
            cell_side=12.0,
            tol=SYMMETRY_TEST_TOL,
            max_attempts=24,
        )


def test_subgroup_assembly_random_init(rng: Generator) -> None:
    atoms = build_symmetric_cluster(
        ["O", "H", "H"],
        "C2v",
        rng,
        cell_side=12.0,
        tol=1e-2,
        max_attempts=40,
    )
    sym = analyze_cluster_symmetry(atoms, tol=1e-2)
    assert contains_required_point_group(
        sym.point_group, "C2v", detected_subgroups=sym.subgroups
    )


def test_random_spherical_honors_target_point_group(rng: Generator) -> None:
    atoms = random_spherical(
        ["O", "H", "H"],
        cell_side=12.0,
        rng=rng,
        target_point_group="C2v",
        symmetry_tol=1e-2,
        max_connectivity_retries=20,
    )
    sym = analyze_cluster_symmetry(atoms, tol=1e-2)
    assert contains_required_point_group(
        sym.point_group, "C2v", detected_subgroups=sym.subgroups
    )


def test_random_spherical_metal_oh(rng: Generator) -> None:
    composition = ["Pt"] * 6
    atoms = random_spherical(
        composition,
        cell_side=cell_side_for_composition(composition),
        rng=rng,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
        max_connectivity_retries=40,
    )
    assert atoms.info.get("scgo_validation_complete") is True
    sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
    assert contains_required_point_group(
        sym.point_group, "Oh", detected_subgroups=sym.subgroups
    )


def test_random_spherical_target_point_group_enforces_blmin_ratio(
    rng: Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """target_point_group path must enforce blmin_ratio / steric_floor."""
    import scgo.symmetry.assembly as sym_assembly
    from tests.helpers import cluster_passes_ga_blmin

    composition = ["Pt"] * 6
    atoms = random_spherical(
        composition,
        cell_side=cell_side_for_composition(composition),
        rng=rng,
        min_distance_factor=0.3,
        blmin_ratio=0.7,
        connectivity_factor=1.3,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert atoms.info.get("scgo_validation_complete") is True
    assert cluster_passes_ga_blmin(atoms, 0.7)

    # Passing clash_factor=steric_floor lets build_symmetric_cluster satisfy an
    # elevated blmin_ratio when connectivity_factor permits it, whereas an
    # inconsistent blmin_ratio > connectivity_factor must be rejected immediately.
    wider = random_spherical(
        composition,
        cell_side=cell_side_for_composition(composition),
        rng=rng,
        min_distance_factor=0.3,
        blmin_ratio=1.1,
        connectivity_factor=1.6,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert cluster_passes_ga_blmin(wider, 1.1)

    with pytest.raises(SCGOValidationError, match="connectivity_factor"):
        random_spherical(
            composition,
            cell_side=cell_side_for_composition(composition),
            rng=rng,
            min_distance_factor=0.3,
            blmin_ratio=2.0,
            connectivity_factor=1.3,
            target_point_group="Oh",
            symmetry_tol=SYMMETRY_TEST_TOL,
        )

    # random_spherical passes steric_floor as clash_factor and validate_fn=None
    # so build_symmetric_cluster enforces blmin_ratio inside _finalize_symmetric_atoms
    # without a redundant outer validation callback.
    seen_kwargs: dict[str, Any] = {}

    def _capture_builder(*_args: Any, **kw: Any) -> Atoms:
        seen_kwargs.update(kw)
        return wider.copy()

    monkeypatch.setattr(sym_assembly, "build_symmetric_cluster", _capture_builder)
    random_spherical(
        composition,
        cell_side=cell_side_for_composition(composition),
        rng=rng,
        min_distance_factor=0.3,
        blmin_ratio=0.7,
        connectivity_factor=1.3,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert seen_kwargs["validate_fn"] is None
    assert seen_kwargs["clash_factor"] == pytest.approx(0.7)


def _assembled_validator(composition: list[str]) -> Callable[[Atoms], bool]:
    def _check(atoms: Atoms) -> bool:
        return _validate_assembled(atoms, composition)

    return _check


def _assert_has_point_group(atoms: Atoms, expected_pg: str) -> None:
    sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
    assert contains_required_point_group(
        sym.point_group,
        expected_pg,
        detected_subgroups=sym.subgroups,
    ), f"{sym.point_group!r} missing {expected_pg!r}"


def _assert_symmetric_diversity(
    case: SymmetryClusterCase, clusters: list[Atoms], label: str
) -> None:
    rmsds = pairwise_kabsch_rmsd(clusters)
    mean_rmsd = float(np.mean(rmsds))
    assert mean_rmsd >= SYMMETRY_INIT_MEAN_RMSD_MIN, (
        f"{case.label} ({label}): mean pairwise Kabsch RMSD {mean_rmsd:.4f} Å "
        f"< {SYMMETRY_INIT_MEAN_RMSD_MIN}"
    )
    frac = sum(1 for d in rmsds if d >= SYMMETRY_INIT_MEAN_RMSD_MIN) / len(rmsds)
    assert frac >= SYMMETRY_INIT_PAIR_FRACTION_MIN, (
        f"{case.label} ({label}): only {frac:.0%} of pairs cleared "
        f"{SYMMETRY_INIT_MEAN_RMSD_MIN} Å"
    )


@pytest.mark.parametrize(
    "case",
    [*SYMMETRY_CLUSTER_CASES, *SYMMETRY_PACKING_CASES],
    ids=case_ids((*SYMMETRY_CLUSTER_CASES, *SYMMETRY_PACKING_CASES)),
)
def test_build_symmetric_cluster_matrix(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Cluster and packing-regression cases assemble connected symmetric clusters."""
    composition = composition_list(case)
    atoms = build_symmetric_cluster(
        composition,
        case.point_group,
        rng,
        cell_side=cell_side_for_composition(composition),
        tol=SYMMETRY_TEST_TOL,
        max_attempts=60,
        validate_fn=_assembled_validator(composition),
    )
    _assert_has_point_group(atoms, case.point_group)
    assert atoms.get_chemical_symbols() == composition


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    SYMMETRY_LARGE_CASES,
    ids=case_ids(SYMMETRY_LARGE_CASES),
)
def test_build_symmetric_cluster_large(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """~100-atom mono-metal Oh via Wyckoff plans (ASE scaffold fallback)."""
    composition = composition_list(case)
    atoms = build_case_cluster(case, rng, max_attempts=40)
    assert len(atoms) == len(composition)
    assert _validate_assembled(atoms, composition)
    _assert_has_point_group(atoms, case.point_group)


@pytest.mark.slow
def test_random_spherical_large_oh(rng: Generator) -> None:
    composition = ["Pt"] * 85
    atoms = random_spherical(
        composition,
        cell_side=cell_side_for_composition(composition),
        rng=rng,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
        max_connectivity_retries=40,
    )
    assert len(atoms) == 85
    _assert_has_point_group(atoms, "Oh")


def test_td_ax4_seed_is_order_independent(rng: Generator) -> None:
    """AX₄ Td ideal seed must work with the unique atom in any list slot."""
    for composition in (
        ["Pt", "Au", "Au", "Au", "Au"],
        ["Au", "Au", "Au", "Au", "Pt"],
        ["Au", "Pt", "Au", "Au", "Au"],
    ):
        atoms = build_symmetric_cluster(
            composition,
            "Td",
            rng,
            cell_side=cell_side_for_composition(composition),
            tol=SYMMETRY_TEST_TOL,
            max_attempts=60,
        )
        _assert_has_point_group(atoms, "Td")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cases", "n_trials", "seed_base", "use_init"),
    [
        (SYMMETRY_CLUSTER_CASES, 3, 10_000, False),
        (SYMMETRY_PACKING_CASES, 3, 20_000, True),
    ],
    ids=["matrix", "packing"],
)
def test_symmetric_assembly_success_rate(
    cases: tuple[SymmetryClusterCase, ...],
    n_trials: int,
    seed_base: int,
    use_init: bool,
) -> None:
    """Each matrix and packing case assembles reliably across seeds."""
    for case in cases:
        composition = composition_list(case)
        ok = 0
        for trial in range(n_trials):
            trial_rng = np.random.default_rng(
                seed_base + trial * 97 + sum(ord(c) for c in case.label)
            )
            try:
                if use_init:
                    atoms = create_initial_cluster(
                        composition,
                        rng=trial_rng,
                        mode="random_spherical",
                        target_point_group=case.point_group,
                        symmetry_tol=SYMMETRY_TEST_TOL,
                        verbosity=0,
                    )
                else:
                    atoms = build_symmetric_cluster(
                        composition,
                        case.point_group,
                        trial_rng,
                        cell_side=cell_side_for_composition(composition),
                        tol=SYMMETRY_TEST_TOL,
                        max_attempts=40,
                        validate_fn=_assembled_validator(composition),
                    )
            except SCGOValidationError:
                continue
            sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
            if contains_required_point_group(
                sym.point_group,
                case.point_group,
                detected_subgroups=sym.subgroups,
            ):
                ok += 1
        assert ok == n_trials, (
            f"{case.label}: assembled {ok}/{n_trials} valid {case.point_group} clusters"
        )


@pytest.mark.parametrize("use_init", [False, True], ids=["builder", "init"])
@pytest.mark.parametrize(
    "case",
    SYMMETRY_INIT_DIVERSITY_CASES,
    ids=case_ids(SYMMETRY_INIT_DIVERSITY_CASES),
)
def test_symmetric_init_diverse_across_seeds(
    case: SymmetryClusterCase, use_init: bool
) -> None:
    """PG-constrained builder and create_initial_cluster explore distinct AU placements."""
    composition = composition_list(case)
    n_trials = 5 if use_init else 6
    seed_base = 40_000 if use_init else 30_000
    clusters: list[Atoms] = []
    for trial in range(n_trials):
        trial_rng = np.random.default_rng(
            seed_base + trial * 89 + sum(ord(c) for c in case.label)
        )
        if use_init:
            atoms = create_initial_cluster(
                composition,
                rng=trial_rng,
                mode="random_spherical",
                target_point_group=case.point_group,
                symmetry_tol=SYMMETRY_TEST_TOL,
                verbosity=0,
            )
        else:
            atoms = build_symmetric_cluster(
                composition,
                case.point_group,
                trial_rng,
                cell_side=cell_side_for_composition(composition),
                tol=SYMMETRY_TEST_TOL,
                max_attempts=60,
                validate_fn=_assembled_validator(composition),
            )
        _assert_has_point_group(atoms, case.point_group)
        clusters.append(atoms)
    _assert_symmetric_diversity(case, clusters, "init" if use_init else "builder")


def test_build_symmetric_cluster_raises_when_wyckoff_plans_empty(
    rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Wyckoff returns no plans, build_symmetric_cluster fails cleanly without legacy fallback."""
    monkeypatch.setattr(
        assembly_mod.molsymm,
        "wyckoff_plans",
        lambda *_args, **_kwargs: [],
    )
    composition = ["Pt"] * 6
    with pytest.raises(
        SCGOValidationError, match="Failed to assemble a valid 'Oh' cluster"
    ):
        build_symmetric_cluster(
            composition,
            "Oh",
            rng,
            cell_side=cell_side_for_composition(composition),
            tol=SYMMETRY_TEST_TOL,
            max_attempts=10,
            validate_fn=_assembled_validator(composition),
        )


def test_build_symmetric_cluster_c1_honors_clash_factor_without_blmin_override(
    rng: Generator,
) -> None:
    """C1 dispatch passes blmin_ratio=None so caller clash_factor < 0.7 is honored."""
    # connectivity_factor=0.65 is below default blmin_ratio=0.7 but above clash_factor=0.5.
    atoms = build_symmetric_cluster(
        ["Pt"] * 3,
        "C1",
        rng,
        cell_side=12.0,
        tol=SYMMETRY_TEST_TOL,
        clash_factor=0.5,
        connectivity_factor=0.65,
    )
    assert len(atoms) == 3


def test_smart_mode_with_target_never_uses_asymmetric_template(
    rng: Generator,
) -> None:
    """Even when the plan allocates a template slot, a target forces assembly."""
    composition = ["Pt"] * 6
    atoms = create_initial_cluster(
        composition,
        rng=rng,
        mode="smart",
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
        verbosity=0,
    )
    sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
    assert contains_required_point_group(
        sym.point_group, "Oh", detected_subgroups=sym.subgroups
    )


def test_template_mode_with_target_still_assembles(rng: Generator) -> None:
    composition = ["Pt"] * 6
    atoms = create_initial_cluster(
        composition,
        rng=rng,
        mode="template",
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
        verbosity=0,
    )
    sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
    assert contains_required_point_group(
        sym.point_group, "Oh", detected_subgroups=sym.subgroups
    )


def test_gas_adsorbate_init_forwards_target_point_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_hierarchical(*_args: Any, **kwargs: Any) -> Atoms:
        captured["pg"] = kwargs.get("target_point_group")
        captured["tol"] = kwargs.get("symmetry_tol")
        return water_c2v_atoms()

    monkeypatch.setattr(
        "scgo.minima_search.core.build_hierarchical_core_fragment_cluster",
        _fake_hierarchical,
    )
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt", "Pt", "Pt", "Pt"],
        adsorbate_symbols=["O"],
        adsorbate_fragment_lengths=[1],
    )
    out = _create_gas_cluster_adsorbate_initial_atoms(
        rng=np.random.default_rng(0),
        adsorbate_definition=ads,
        adsorbate_fragment_template=Atoms("O"),
        target_point_group="Oh",
        symmetry_tol=1e-2,
    )
    assert captured["pg"] == "Oh"
    assert captured["tol"] == 1e-2
    assert len(out) == len(water_c2v_atoms())


def test_libmolsymm_minimum_version_requirement() -> None:
    """Installed libmolsymm and pyproject.toml must both enforce >= 3.3.0."""
    import importlib.metadata
    import tomllib
    from pathlib import Path

    import molsymm
    from packaging.requirements import Requirement
    from packaging.version import Version

    min_ver = Version("3.3.0")
    dist_ver = Version(importlib.metadata.version("libmolsymm"))
    mod_ver = Version(str(getattr(molsymm, "__version__", "0.0.0")))
    assert dist_ver >= min_ver
    assert mod_ver >= min_ver

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    molsymm_reqs = [Requirement(d) for d in deps if Requirement(d).name == "libmolsymm"]
    assert len(molsymm_reqs) == 1
    spec = molsymm_reqs[0].specifier
    assert not spec.contains(Version("3.2.0"), prereleases=True)
    assert spec.contains(min_ver)


def test_wyckoff_weyl_chamber_sampling_never_collapses_general_orbits() -> None:
    """Weyl-chamber interior sampling must never collapse general orbits onto walls."""
    import molsymm
    from scipy.spatial.distance import pdist

    for pg, mult, label in (("D2d", 8, "8a"), ("Oh", 48, "48a")):
        sites = {str(s.label): s for s in molsymm.wyckoff_positions(pg)}
        plan = next(
            p
            for p in molsymm.wyckoff_plans(pg, [78] * mult)
            if len(p.orbits) == 1 and str(p.orbits[0].label) == label
        )
        local_rng = np.random.default_rng(123)
        for _ in range(80):
            au = assembly_mod._sample_wyckoff_au_position(sites[label], 1.0, local_rng)
            assembled = plan.assemble(np.asfortranarray(au[None, :], dtype=np.float64))
            xyz = np.asarray(assembled.frame_xyz, dtype=np.float64)
            assert xyz.shape == (mult, 3)
            assert float(pdist(xyz).min()) > 0.03


def test_wyckoff_initial_scales_stagger_collinear_spine_and_deterministic_sort() -> (
    None
):
    """Stacked 1-dof rays with an origin atom must stagger, and sort keys must break ties."""
    import molsymm

    zs = [78] * 15 + [27] * 6 + [26] * 2
    plans = list(molsymm.wyckoff_plans("D2d", zs))
    assert len(plans) > 4
    keys = [assembly_mod._wyckoff_pack_sort_key(p, zs) for p in plans]
    assert len(set(keys)) == len(plans)
    reversed_plans = plans[::-1]
    forward = sorted(plans, key=lambda p: assembly_mod._wyckoff_pack_sort_key(p, zs))
    backward = sorted(
        reversed_plans, key=lambda p: assembly_mod._wyckoff_pack_sort_key(p, zs)
    )
    assert [
        tuple((str(o.label), int(o.atomic_number)) for o in p.orbits) for p in forward
    ] == [
        tuple((str(o.label), int(o.atomic_number)) for o in p.orbits) for p in backward
    ]

    sites = {str(s.label): s for s in molsymm.wyckoff_positions("D2d")}
    top_plan = forward[0]
    local_rng = np.random.default_rng(7)
    free_dirs = [
        assembly_mod._sample_wyckoff_au_position(sites[str(o.label)], 1.0, local_rng)
        for o in top_plan.orbits
        if int(o.degrees_of_freedom) > 0
    ]
    scales = assembly_mod._initial_free_scales(
        list(top_plan.orbits), free_dirs, sites, 2.5, local_rng
    )
    free_labels = [
        str(o.label) for o in top_plan.orbits if int(o.degrees_of_freedom) > 0
    ]
    z_axis_scales = sorted(
        float(s) for lbl, s in zip(free_labels, scales, strict=True) if lbl == "2a"
    )
    assert len(z_axis_scales) >= 3
    assert z_axis_scales[0] >= 2.2
    assert z_axis_scales[1] - z_axis_scales[0] >= 1.5
    assert z_axis_scales[2] - z_axis_scales[1] >= 1.5


def test_linear_axial_builder_and_high_mismatch_wyckoff_packing() -> None:
    """Linear axial builder and high-mismatch Wyckoff plans assemble valid clusters."""
    local_rng = np.random.default_rng(2026)
    for pg, comp in (
        ("Cinfv", ["C", "O", "S"]),
        ("Cinfv", ["Pt"] * 4),
        ("Dinfh", ["Pt", "C", "O", "C", "Pt"]),
        ("Dinfh", ["Pt"] * 6),
        ("D2h", ["La"] * 2 + ["Ni"] * 6),
        ("Td", ["Pt"] * 4 + ["H"] * 4),
    ):

        def _check_valid(a: Atoms, c: list[str] = comp) -> bool:
            return bool(
                validate_cluster(
                    a, composition=c, sort_atoms=False, raise_on_failure=False
                )[1]
            )

        atoms = build_symmetric_cluster(
            comp,
            pg,
            local_rng,
            cell_side=24.0,
            tol=1e-2,
            validate_fn=_check_valid,
        )
        sym = analyze_cluster_symmetry(atoms, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, pg, detected_subgroups=sym.subgroups
        )

    with pytest.raises(SCGOValidationError, match="Dinfh inversion parity"):
        build_symmetric_cluster(
            ["C", "N", "O", "O"], "Dinfh", local_rng, cell_side=20.0
        )


def test_pack_try_wyckoff_respects_low_clash_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_pack_try_wyckoff passes caller clash_factor directly without clamping up to 0.7."""
    from scgo.symmetry.assembly import build_wyckoff_cluster

    seen_floors: list[float] = []
    orig_pack = assembly_mod.pack_affine_symmetric_basis

    def _spy_pack(*args: Any, **kwargs: Any):
        seen_floors.append(float(kwargs["steric_floor"]))
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(assembly_mod, "pack_affine_symmetric_basis", _spy_pack)

    atoms = build_wyckoff_cluster(
        ["Pt"] * 4 + ["Pd"] * 2,
        "C2v",
        np.random.default_rng(123),
        cell_side=20.0,
        tol=1e-2,
        enable_pack_search=True,
        clash_factor=0.45,
        connectivity_factor=0.65,
    )
    assert atoms is not None and len(atoms) == 6
    assert seen_floors and all(f == pytest.approx(0.45) for f in seen_floors)


@pytest.mark.parametrize(
    ("pg", "comp", "clash_factor", "connectivity_factor"),
    [
        ("Dinfh", ["Pt"] * 4, 0.4, 0.6),
        ("Cinfv", ["C", "O", "S"], 0.4, 0.6),
        ("Dinfh", ["Pt"] * 4, 1.3, 1.7),
        ("Cinfv", ["Pt"] * 4, 1.3, 1.7),
    ],
)
def test_linear_axial_builder_honors_custom_clash_connectivity_window(
    pg: str, comp: list[str], clash_factor: float, connectivity_factor: float
) -> None:
    """_build_linear_axial_cluster adapts bond scales to custom clash/connectivity windows."""
    atoms = build_symmetric_cluster(
        comp,
        pg,
        np.random.default_rng(314),
        cell_side=30.0,
        tol=1e-2,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )
    _assert_has_point_group(atoms, pg)
    _, ok, msg = validate_cluster(
        atoms,
        composition=comp,
        min_distance_factor=clash_factor,
        connectivity_factor=connectivity_factor,
        sort_atoms=False,
        raise_on_failure=False,
    )
    assert ok, msg


def test_rescale_min_pairwise_clamps_low_clash_factor_to_hard_cap() -> None:
    """_rescale_min_pairwise clamps clash_factor via effective_clash_factor matching positions_geometry_ok."""
    from scipy.spatial.distance import pdist

    from scgo.initialization.atomic_radii import get_covalent_radius_by_z
    from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
    from scgo.symmetry.assembly import _rescale_min_pairwise

    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    scaled = _rescale_min_pairwise(
        xyz, target_nn=2.5, zs=[78, 78], clash_factor=0.1, cf_min=0.35
    )
    min_ratio = float(pdist(scaled).min()) / (2.0 * get_covalent_radius_by_z(78))
    assert min_ratio == pytest.approx(CLASH_HARD_CAP_FACTOR, abs=1e-9)
