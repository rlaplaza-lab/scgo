"""Targeted CPU regressions for skewed/1D PBC MIC, slab layering, multi-fragment GA, and DB sync."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.db import connect as ase_db_connect
from ase_ga.utilities import closest_distances_generator

from scgo.algorithms.ga_operators import (
    create_ga_pairing,
    create_mutation_operators,
)
from scgo.algorithms.geneticalgorithm_go_torchsim import ga_go
from scgo.algorithms.partition_metadata import maybe_apply_mobile_core_ads_tags
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_same_moiety_mask,
    mobile_self_clash_arrays,
)
from scgo.ase_ga_patches.mutations import BreathingMutation, FlatteningMutation
from scgo.ase_ga_patches.mutations._projection import project_steric_and_connectivity
from scgo.cluster_adsorbate.placement import place_fragment_on_cluster
from scgo.cluster_adsorbate.sites import (
    clear_surface_site_cache,
    get_or_compute_planar_layer_site_candidates,
)
from scgo.database import HPC_DATABASE_EXCEPTIONS
from scgo.database.connection import stat_sqlite_fingerprint
from scgo.database.registry import get_registry
from scgo.database.sync import PRESET_HPC, database_retry
from scgo.metadata.db_stamp import stamp_db
from scgo.metadata.persist import mark_final_minima_in_db
from scgo.surface import normalize_slab_pbc
from scgo.surface.layers import _adaptive_interlayer_threshold
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import (
    make_graphite_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.system_types import AdsorbateDefinition
from scgo.utils.geometry_math import gauss_reduce_2d_vectors, in_plane_mic_distance_sq


def test_in_plane_mic_distance_sq_exact_across_skewed_2d_and_nonorthogonal_1d_cells() -> (
    None
):
    """Gauss-reduced 2D Voronoi MIC and rotated 1D MIC match brute-force lattice enumeration."""
    # 1. Highly skewed acute 2D cell where n_a, n_b in {-1, 0, 1} fails (shortest image is at (1, -3))!
    a_vec = np.array([3.0, 0.0])
    b_vec = np.array([8.8, 1.1])  # b nearly 3*a + small y -> acute angle ~ 7 deg!
    reduced, u_mat = gauss_reduce_2d_vectors(np.vstack([a_vec, b_vec]))
    assert abs(round(float(np.linalg.det(u_mat)))) == 1
    np.testing.assert_allclose(u_mat @ np.vstack([a_vec, b_vec]), reduced, atol=1e-12)

    cell_2d = np.array([[3.0, 0.0, 0.0], [8.8, 1.1, 0.0], [0.0, 0.0, 20.0]])
    rng = np.random.default_rng(2026)
    pts_a = rng.uniform(-3.0, 3.0, size=(12, 2))
    pts_b = rng.uniform(-3.0, 3.0, size=(12, 2))
    pts_a_3d = np.column_stack([pts_a, np.zeros(12)])
    pts_b_3d = np.column_stack([pts_b, np.full(12, 5.0)])
    got_2d = in_plane_mic_distance_sq(
        pts_a_3d,
        pts_b_3d,
        cell=cell_2d,
        pbc=(True, True, False),
        surface_normal_axis=2,
    )

    # Brute-force reference over m, n in [-25, 25] covering full [-3, 3] span (|n| <= 6 -> |m| <= 18)
    ref_2d = np.full((12, 12), np.inf, dtype=float)
    for m in range(-25, 26):
        for n in range(-25, 26):
            shift = m * a_vec + n * b_vec
            d = pts_a[:, None, :] - (pts_b[None, :, :] + shift[None, None, :])
            ref_2d = np.minimum(ref_2d, np.sum(d * d, axis=-1))
    np.testing.assert_allclose(got_2d, ref_2d, atol=1e-10)

    # 2. 1D PBC along a tilted non-axis-aligned lattice vector + zero-vector guard
    v1 = np.array([3.2, 2.4])  # length = 4.0
    cell_1d = np.array([[3.2, 2.4, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 15.0]])
    p0 = np.array([[0.1, 0.2, 0.0]])
    p1 = np.array([[0.1 + 2.9 * v1[0], 0.2 + 2.9 * v1[1], 1.5]])
    d2_1d = in_plane_mic_distance_sq(
        p0, p1, cell=cell_1d, pbc=(True, False, False), surface_normal_axis=2
    )
    assert float(d2_1d[0, 0]) == pytest.approx((0.1 * 4.0) ** 2, abs=1e-10)

    zero_cell = np.zeros((3, 3), dtype=float)
    d2_zero = in_plane_mic_distance_sq(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[3.0, 4.0, 1.0]]),
        cell=zero_cell,
        pbc=(True, False, False),
        surface_normal_axis=2,
    )
    assert float(d2_zero[0, 0]) == pytest.approx(25.0)


def test_adaptive_interlayer_threshold_resists_microjitter_and_vacancy_buckling() -> (
    None
):
    """Micro-jitter (1e-4 A) plus 0.22 A vacancy buckling still split crystallographic layers cleanly."""
    rng = np.random.default_rng(7)
    z0 = rng.normal(0.0, 1e-4, size=16)
    z1 = 2.25 + rng.normal(0.0, 1e-4, size=16)
    z2 = 4.50 + rng.normal(0.0, 1e-4, size=15)
    # One atom near a top-layer vacancy buckles downward by 0.22 A (still well inside layer 2!).
    z2_buckled = np.append(z2, 4.50 - 0.22)
    all_z = np.sort(np.concatenate([z0, z1, z2_buckled]))

    thresh = _adaptive_interlayer_threshold(all_z)
    # Must exceed the 0.22 A intra-layer buckling gap and stay well below the 2.03 A interlayer gap!
    assert 0.35 < float(thresh) < 1.90


def test_planar_site_cache_separates_ndoped_from_pristine_and_unwrapped_periodic_placement() -> (
    None
):
    """``_PLANAR_SITE_CACHE`` distinguishes N-doped vs pristine identical-coordinate layers, and unwrapped periodic placement wraps cleanly."""
    clear_surface_site_cache()
    pristine = make_graphite_surface_config().slab
    doped = pristine.copy()
    # Replace two top-layer carbons with nitrogen at identical Cartesian coordinates!
    nums = doped.numbers.copy()
    nums[-1] = 7
    nums[-4] = 7
    doped.numbers = nums

    from scgo.cluster_adsorbate.sites import _PLANAR_SITE_CACHE

    sites_c = get_or_compute_planar_layer_site_candidates(
        pristine, surface_normal_axis=2, connectivity_factor=1.8
    )
    sites_c_hit = get_or_compute_planar_layer_site_candidates(
        pristine, surface_normal_axis=2, connectivity_factor=1.8
    )
    assert len(_PLANAR_SITE_CACHE) == 1
    assert sites_c["vertex"][0] is sites_c_hit["vertex"][0]

    sites_n = get_or_compute_planar_layer_site_candidates(
        doped, surface_normal_axis=2, connectivity_factor=1.8
    )
    assert len(_PLANAR_SITE_CACHE) == 2
    assert sites_c["vertex"][0] is not sites_n["vertex"][0]

    # Unwrapped periodic cluster coordinates (+3 cell vectors away) still place OH at valid bonded distance!
    slab = fcc111("Pt", size=(3, 3, 2), vacuum=8.0, orthogonal=False)
    normalize_slab_pbc(slab)
    top_z = float(slab.positions[:, 2].max())
    shift_3x = 3.0 * np.asarray(slab.cell[0]) - 2.0 * np.asarray(slab.cell[1])
    cluster = Atoms(
        "Pt3",
        positions=np.array(
            [
                [2.5, 2.0, top_z + 2.1],
                [5.0, 2.0, top_z + 2.1],
                [3.75, 4.15, top_z + 2.1],
            ]
        )
        + shift_3x,
        cell=slab.cell,
        pbc=slab.pbc,
    )
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    placed = place_fragment_on_cluster(
        cluster,
        oh,
        np.random.default_rng(11),
        clash_atoms=slab,
        uses_surface=True,
    )
    assert placed is not None
    combined_placed = cluster + placed
    # Minimum MIC distance from placed O atom (index 3) to the Pt3 core (0..2) must be a clash-free Pt-O bond (>= blmin=1.41 A).
    d_o_pt = [float(combined_placed.get_distance(k, 3, mic=True)) for k in range(3)]
    assert 1.40 <= min(d_o_pt) <= 2.7


def test_slab_clash_checker_wraps_multi_cell_offsets_and_preserves_rigid_moiety() -> (
    None
):
    """``SlabClashChecker`` detects clashes for unwrapped ``>= 2L`` coordinates while projection keeps rigid ``OH`` bond length."""
    slab = fcc111("Pt", size=(3, 3, 2), vacuum=8.0, orthogonal=False)
    normalize_slab_pbc(slab)
    top_pt = slab.positions[-1].copy()
    blmin = closest_distances_generator([1, 8, 78], ratio_of_covalent_radii=0.7)
    checker = SlabClashChecker(
        slab.numbers,
        slab.positions,
        np.asarray(slab.cell),
        np.asarray(slab.pbc),
        blmin,
    )

    # Shift clashing OH by +2*a - 3*b so single-cell [-1, 0, 1] shifts would miss the slab!
    far_shift = 2.0 * np.asarray(slab.cell[0]) - 3.0 * np.asarray(slab.cell[1])
    oh_pos = np.array(
        [
            top_pt + np.array([0.05, 0.0, 0.30]) + far_shift,  # clashes with top_pt!
            top_pt + np.array([0.05, 0.0, 1.27]) + far_shift,
        ]
    )
    assert checker.is_too_close(np.array([8, 1]), oh_pos) is True

    d_before = float(np.linalg.norm(oh_pos[1] - oh_pos[0]))
    relieved = project_steric_and_connectivity(
        oh_pos,
        np.array([8, 1]),
        blmin,
        cell=slab.cell,
        pbc=slab.pbc,
        tags=np.array([1, 1]),
        use_tags=True,
        slab=slab,
        test_dist_to_slab=True,
        use_mic=True,
        check_connectivity=False,
    )
    assert checker.is_too_close(np.array([8, 1]), relieved) is False
    d_after = float(np.linalg.norm(relieved[1] - relieved[0]))
    assert d_after == pytest.approx(d_before, abs=1e-6)


def test_mutable_core_split_tag_zero_clash_and_multi_fragment_ads_breathing_flattening() -> (
    None
):
    """Mutable core checks ``(tag=0, tag=0)`` clashes & intra-core rattle/twist, while 2-OH breathing/flattening keep O-H bonds rigid."""
    # 1. split_tag_zero=True catches Pt-Pt overlap inside tag==0 while keeping tag==1 O-H internal bond exempt.
    atoms = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.40, 0.0, 0.0],  # severe Pt-Pt overlap inside tag==0!
            [0.0, 2.1, 0.0],
            [0.0, 2.1, 0.97],
        ],
        tags=[0, 0, 1, 1],
    )
    atoms.center(vacuum=6.0)
    blmin = {
        (78, 78): 1.9,
        (78, 8): 1.4,
        (8, 78): 1.4,
        (78, 1): 1.1,
        (1, 78): 1.1,
        (8, 1): 1.2,
        (1, 8): 1.2,
        (8, 8): 1.0,
        (1, 1): 0.6,
    }
    # Notice blmin[(8,1)] = 1.2 > 0.97, yet tag==1 internal O-H is exempt while tag==0 Pt-Pt clash IS caught!
    tags = atoms.get_tags()
    assert (
        mobile_self_clash_arrays(
            atoms.get_atomic_numbers(),
            atoms.get_positions(),
            atoms.get_pbc(),
            atoms.get_cell(),
            blmin,
            tags=tags,
            skip_mask=build_same_moiety_mask(tags, split_tag_zero=True),
            split_tag_zero=True,
        )
        is True
    )
    assert (
        mobile_self_clash_arrays(
            atoms.get_atomic_numbers(),
            atoms.get_positions(),
            atoms.get_pbc(),
            atoms.get_cell(),
            blmin,
            tags=tags,
            skip_mask=build_same_moiety_mask(tags, split_tag_zero=False),
            split_tag_zero=False,
        )
        is False
    )

    # CutAndSplicePairing with split_core_tag=True rejects overlapping tag==0 core offspring.
    ads_def_2oh = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    comp = ["Pt", "Pt", "Pt", "Pt", "O", "H", "O", "H"]
    parent = Atoms(
        "Pt4O2H2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.55, 0.0, 0.0],
            [1.28, 2.20, 0.0],
            [1.28, 0.73, 2.08],
            [-0.4, -0.3, 1.95],
            [-0.4, -0.3, 2.92],
            [2.95, -0.3, 1.95],
            [2.95, -0.3, 2.92],
        ],
    )
    parent.center(vacuum=6.0)
    maybe_apply_mobile_core_ads_tags(
        parent, 0, comp, ads_def_2oh, "gas_cluster_adsorbate"
    )
    assert list(parent.get_tags()) == [0, 0, 0, 0, 1, 1, 2, 2]

    blmin_real = closest_distances_generator([1, 8, 78], ratio_of_covalent_radii=0.7)
    pairing = create_ga_pairing(
        parent,
        len(comp),
        blmin=blmin_real,
        rng=np.random.default_rng(3),
        system_type="gas_cluster_adsorbate",
        composition=comp,
        adsorbate_definition=ads_def_2oh,
        freeze_core_geometry=False,
        exploratory_crossover_probability=0.0,
    )
    from scgo.symmetry.operators import FragmentThenStructuralPairing

    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert pairing.structural.split_core_tag is True

    # create_mutation_operators sets split_core_tag=True on rattle and rotational so core Pt4 deforms internally!
    ops, nm = create_mutation_operators(
        comp,
        len(comp),
        blmin_real,
        rng=np.random.default_rng(9),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def_2oh,
        freeze_core_geometry=False,
    )
    rattle_op = ops[nm["rattle"]]
    assert rattle_op.split_core_tag is True
    p_in = parent.copy()
    p_in.info["confid"] = 1
    core_deformed = False
    core_before = parent.positions[:4].copy()
    for _ in range(8):
        rattled = rattle_op.mutate(p_in)
        assert rattled is not None
        assert float(rattled.get_distance(4, 5)) == pytest.approx(0.97, abs=1e-6)
        assert float(rattled.get_distance(6, 7)) == pytest.approx(0.97, abs=1e-6)
        # Intra-core Pt-Pt distances must change (not frozen as one rigid tag-0 body)!
        d_before = np.linalg.norm(
            core_before[:, None, :] - core_before[None, :, :], axis=-1
        )
        d_after = np.linalg.norm(
            rattled.positions[:4, None, :] - rattled.positions[None, :4, :], axis=-1
        )
        if float(np.max(np.abs(d_after - d_before))) > 1e-4:
            core_deformed = True
            break
    assert core_deformed is True

    # Multi-fragment breathing_ads and flattening_ads translate each OH fragment rigidly without stretching O-H!
    breath_ads = BreathingMutation(
        blmin_real,
        len(comp),
        "gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1, 2],
        rng=np.random.default_rng(12),
    )
    b_child = breath_ads.mutate(p_in)
    assert b_child is not None
    assert float(b_child.get_distance(4, 5)) == pytest.approx(0.97, abs=1e-6)
    assert float(b_child.get_distance(6, 7)) == pytest.approx(0.97, abs=1e-6)

    flat_ads = FlatteningMutation(
        blmin_real,
        len(comp),
        "gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1, 2],
        thickness_factor=0.5,
        rng=np.random.default_rng(15),
    )
    f_child = flat_ads.mutate(p_in)
    assert f_child is not None
    assert float(f_child.get_distance(4, 5)) == pytest.approx(0.97, abs=1e-6)
    assert float(f_child.get_distance(6, 7)) == pytest.approx(0.97, abs=1e-6)


@pytest.mark.slow
def test_multi_fragment_surface_adsorbate_multi_generation_ga_runs_cleanly(
    tmp_path: Path,
) -> None:
    """Multi-generation ``surface_adsorbate`` GA with 2 ``OH`` fragments on top-layer-searchable slab succeeds (``niter=2``)."""
    cfg0 = make_n_doped_graphite_surface_config(
        slab_layers=2,
        slab_repeat_xy=3,
        vacuum=10.0,
        n_dopants=1,
        seed=42,
        structure_connectivity_factor=1.8,
    )
    cfg, _part = prepare_slab_search_surface_config(cfg0)
    oh1 = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    oh2 = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    minima = ga_go(
        ["O", "H", "O", "H"],
        str(tmp_path / "surf_ads_2oh_ga"),
        np.random.default_rng(21),
        EMT(),
        population_size=4,
        niter=2,
        niter_local_relaxation=6,
        fmax=0.5,
        n_jobs_population_init=1,
        verbosity=0,
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh1, oh2],
        freeze_adsorbate_internal_geometry=True,
        connectivity_factor=1.8,
    )
    assert len(minima) >= 1
    from scgo.system_types import (
        StructureValidationPolicy,
        validate_minimum_structure,
    )

    n_slab = len(cfg.slab)
    ref_fixed_pos = cfg.slab.get_positions()[: _part.n_fixed]
    for e, st in minima:
        probe = st.copy()
        probe.calc = EMT()
        assert np.isfinite(e) and e == pytest.approx(
            float(probe.get_potential_energy()), abs=1e-3
        )
        assert len(st) == n_slab + 4
        assert np.allclose(
            st.get_positions()[: _part.n_fixed], ref_fixed_pos, atol=1e-6
        )
        assert float(st.get_distance(n_slab, n_slab + 1, mic=True)) == pytest.approx(
            0.97, abs=1e-3
        )
        assert float(
            st.get_distance(n_slab + 2, n_slab + 3, mic=True)
        ) == pytest.approx(0.97, abs=1e-3)
        validate_minimum_structure(
            st,
            system_type="surface_adsorbate",
            surface_config=cfg,
            n_slab=n_slab,
            adsorbate_definition=ads_def,
            validation=StructureValidationPolicy(connectivity_factor=1.8),
        )


def test_mark_final_minima_updates_ase_index_tables_and_db_retry_and_journal_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mark_final_minima_in_db`` enables ``db.select(final_unique_minimum=True)``, ``database_retry`` fails fast on SQL syntax error, and ``-journal`` changes SQLite fingerprint."""
    # 1. ASE select(final_unique_minimum=True) and select(final_rank=1) work after mark_final_minima_in_db!
    db_path = tmp_path / "indexed.db"
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.55, 0.0, 0.0]])
    with ase_db_connect(str(db_path)) as db:
        db.write(
            pt2,
            relaxed=True,
            key_value_pairs={
                "run_id": "run_idx",
                "raw_score": -4.2,
                "final_id": "fid-indexed-1",
            },
        )
    stamp_db(db_path)
    get_registry(tmp_path).register_database(db_path, run_id="run_idx")

    tagged_atoms = pt2.copy()
    tagged_atoms.info["key_value_pairs"] = {"run_id": "run_idx"}
    summary = mark_final_minima_in_db(
        [
            {
                "atoms": tagged_atoms,
                "final_id": "fid-indexed-1",
                "rank": 1,
                "final_written": "min_001.xyz",
            }
        ],
        base_dir=tmp_path,
    )
    assert summary["rows_updated"] == 1
    with ase_db_connect(str(db_path)) as db:
        selected = list(db.select(final_unique_minimum=True))
        assert len(selected) == 1
        assert selected[0].final_rank == 1
        assert selected[0].final_written == "min_001.xyz"

    # 2. SQLite file fingerprint tracks -journal sidecar changes.
    fp_before = stat_sqlite_fingerprint(db_path)
    journal_sidecar = Path(f"{db_path}-journal")
    journal_sidecar.write_bytes(b"rollback-journal-header")
    fp_with_journal = stat_sqlite_fingerprint(db_path)
    assert fp_with_journal != fp_before
    journal_sidecar.unlink()

    # 3. database_retry under HPC_DATABASE_EXCEPTIONS raises permanent sqlite3.OperationalError immediately without sleeping.
    monkeypatch.setattr(
        "scgo.database.sync.time.sleep",
        lambda _s: (_ for _ in ()).throw(
            AssertionError("must not sleep on schema error")
        ),
    )
    calls = 0

    def _bad_sql() -> None:
        nonlocal calls
        calls += 1
        raise sqlite3.OperationalError("no such column: bogus_col")

    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        database_retry(
            _bad_sql,
            config=PRESET_HPC,
            exception_types=HPC_DATABASE_EXCEPTIONS,
            operation_name="test_permanent_sql_error",
        )
    assert calls == 1
