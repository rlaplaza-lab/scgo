"""Tests for symmetry-aware seed rescue, Wyckoff growth, coset replication, and combination."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from numpy.random import Generator
from scipy.spatial.distance import pdist

from scgo.initialization.initializers import (
    create_initial_cluster_batch,
    plan_batch_initialization,
)
from scgo.initialization.random_spherical import grow_from_seed
from scgo.initialization.seed_combiners import combine_and_grow, combine_seeds
from scgo.metadata.atoms import get_tag
from scgo.symmetry._frames import verify_positions_invariant_under_ops
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.assembly import build_symmetric_cluster
from scgo.symmetry.seed_symmetry import (
    ScreenedSeedCandidate,
    SymmetricSeedRole,
    _align_atoms_to_ops,
    _cotton_group_data,
    assemble_symmetric_seeds,
    combine_seeds_symmetric,
    rescue_exact_seed_for_point_group,
)
from scgo.utils.geometry_math import random_rotation_matrix
from tests.helpers import (
    assert_cluster_valid,
    cluster_passes_ga_blmin,
    create_paired_rngs,
)
from tests.symmetry_fixtures import assert_has_point_group, write_seed_db

_TOL = 1e-2


def _octahedron_pt6(bond: float = 2.72) -> Atoms:
    a = bond / np.sqrt(2.0)
    pos = np.array(
        [
            [a, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.0, -a, 0.0],
            [0.0, 0.0, a],
            [0.0, 0.0, -a],
        ],
        dtype=float,
    )
    return Atoms("Pt6", positions=pos)


def _tetrahedron_pt4(bond: float = 2.72) -> Atoms:
    s = bond / (2.0 * np.sqrt(2.0))
    pos = np.array(
        [
            [s, s, s],
            [s, -s, -s],
            [-s, s, -s],
            [-s, -s, s],
        ],
        dtype=float,
    )
    return Atoms("Pt4", positions=pos)


def _c2v_pt4_butterfly(bond: float = 2.72) -> Atoms:
    # Two atoms on xz mirror plane, two on yz mirror plane -> exact C2v
    pos = np.array(
        [
            [0.5 * bond, 0.0, 0.45 * bond],
            [-0.5 * bond, 0.0, 0.45 * bond],
            [0.0, 0.5 * bond, -0.45 * bond],
            [0.0, -0.5 * bond, -0.45 * bond],
        ],
        dtype=float,
    )
    return Atoms("Pt4", positions=pos)


def _c2v_pt2au2(bond: float = 2.70) -> Atoms:
    pos = np.array(
        [
            [0.5 * bond, 0.0, 0.4 * bond],
            [-0.5 * bond, 0.0, 0.4 * bond],
            [0.0, 0.52 * bond, -0.4 * bond],
            [0.0, -0.52 * bond, -0.4 * bond],
        ],
        dtype=float,
    )
    return Atoms(["Pt", "Pt", "Au", "Au"], positions=pos)


def _cs_pt4() -> Atoms:
    # Mirror plane y = 0, asymmetric along x and z -> exact Cs
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.4],
            [1.1, 1.35, 1.8],
            [1.1, -1.35, 1.8],
        ],
        dtype=float,
    )
    return Atoms("Pt4", positions=pos)


def _c3v_pt3(bond: float = 2.70) -> Atoms:
    r = bond / np.sqrt(3.0)
    angles = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    pos = np.array([[r * np.cos(a), r * np.sin(a), 0.0] for a in angles], dtype=float)
    return Atoms("Pt3", positions=pos)


def _asymmetric_c1_pt(n: int, seed: int = 17) -> Atoms:
    """Deterministic genuinely asymmetric (C1) connected Pt_n cluster."""
    rng = np.random.default_rng(seed)
    pts = [np.zeros(3)]
    for i in range(1, n):
        anchor = pts[i - 1]
        for _ in range(200):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            # Break planar/axial degeneracies deliberately
            d = d + np.array([0.11 * i, -0.07 * (i % 3), 0.13 * (i % 2)])
            d /= np.linalg.norm(d)
            cand = anchor + 2.65 * d
            if all(np.linalg.norm(cand - p) >= 2.25 for p in pts):
                pts.append(cand)
                break
    atoms = Atoms(["Pt"] * len(pts), positions=np.vstack(pts))
    assert analyze_cluster_symmetry(atoms, tol=_TOL).point_group == "C1"
    return atoms


_write_seed_db = write_seed_db


class TestCottonFrameAlignment:
    """_align_atoms_to_ops maps rotated finite-PG seeds onto Cotton ops."""

    @pytest.mark.parametrize(
        "pg,comp",
        [
            ("Cs", ["Pt"] * 4),
            ("Ci", ["Pt"] * 4),
            ("C2", ["Pt"] * 4),
            ("C3", ["Pt"] * 6),
            ("C2v", ["Pt"] * 4),
            ("C3v", ["Pt"] * 4),
            ("C4v", ["Pt"] * 5),
            ("D2h", ["Pt"] * 6),
            ("D3h", ["Pt"] * 6),
            ("D2d", ["Pt"] * 4),
            ("Td", ["Pt"] * 4),
            ("Oh", ["Pt"] * 6),
        ],
    )
    def test_rotated_seed_aligns_to_cotton_frame(
        self, pg: str, comp: list[str]
    ) -> None:
        rng = np.random.default_rng(101 + len(pg))
        atoms = build_symmetric_cluster(comp, pg, rng, cell_side=20.0, tol=_TOL)
        rot = random_rotation_matrix(rng)
        rotated = atoms.copy()
        rotated.set_positions(rotated.get_positions() @ rot.T)

        gdata = _cotton_group_data(pg)
        cotton_xyz = _align_atoms_to_ops(rotated, pg, gdata.ops, tol=_TOL, rng=rng)
        assert cotton_xyz is not None
        assert verify_positions_invariant_under_ops(
            list(rotated.get_atomic_numbers()), cotton_xyz, gdata.ops, tol=2e-2
        )

    @pytest.mark.parametrize(
        "seed_fn,target_pg",
        [
            (_octahedron_pt6, "C2v"),
            (_octahedron_pt6, "D2h"),
            (_tetrahedron_pt4, "C3v"),
            (_tetrahedron_pt4, "D2d"),
            (_tetrahedron_pt4, "C2v"),
        ],
    )
    def test_supergroup_selects_and_aligns_to_cotton_frame(
        self, seed_fn, target_pg: str, rng: Generator
    ) -> None:
        seed = seed_fn()
        rot = random_rotation_matrix(rng)
        seed.set_positions(seed.get_positions() @ rot.T)
        gdata = _cotton_group_data(target_pg)
        cotton_xyz = _align_atoms_to_ops(seed, target_pg, gdata.ops, tol=_TOL, rng=rng)
        assert cotton_xyz is not None
        assert verify_positions_invariant_under_ops(
            list(seed.get_atomic_numbers()), cotton_xyz, gdata.ops, tol=2e-2
        )


class TestExactSeedRescue:
    """Case 1: exact reuse keeps supergroups, snaps near-symmetric, discards wrong."""

    def test_supergroup_match_kept_as_is(self) -> None:
        oct_pt6 = _octahedron_pt6()
        orig_dists = np.sort(pdist(oct_pt6.get_positions()))

        for target_pg in ("Oh", "D2h", "C2v"):
            rescued = rescue_exact_seed_for_point_group(
                oct_pt6,
                target_pg,
                composition=["Pt"] * 6,
                cell_side=20.0,
                tol=_TOL,
            )
            assert rescued is not None
            assert_has_point_group(
                rescued, target_pg, tol=_TOL, use_known_higher_groups=False
            )
            assert np.allclose(
                np.sort(pdist(rescued.get_positions())), orig_dists, atol=1e-6
            )
            assert get_tag(rescued, "scgo_reused_from_previous_search") is True
            assert cluster_passes_ga_blmin(rescued, 0.7)

    def test_slightly_broken_seed_rescued_within_rmsd_max(self) -> None:
        oct_pt6 = _octahedron_pt6()
        rng = np.random.default_rng(7)
        perturbed = oct_pt6.copy()
        perturbed.set_positions(
            perturbed.get_positions()
            + rng.normal(scale=0.006, size=perturbed.positions.shape)
        )
        assert analyze_cluster_symmetry(perturbed, tol=1e-3).point_group == "C1"

        rescued = rescue_exact_seed_for_point_group(
            perturbed,
            "Oh",
            composition=["Pt"] * 6,
            cell_side=20.0,
            tol=1e-3,
            rmsd_max=0.05,
        )
        assert rescued is not None
        assert_has_point_group(rescued, "Oh", tol=1e-3, use_known_higher_groups=False)
        assert_cluster_valid(rescued, ["Pt"] * 6)
        assert cluster_passes_ga_blmin(rescued, 0.7)

    def test_genuinely_wrong_or_over_rmsd_seed_discarded(self) -> None:
        c1_pt6 = _asymmetric_c1_pt(6)
        assert (
            rescue_exact_seed_for_point_group(
                c1_pt6,
                "Oh",
                composition=["Pt"] * 6,
                cell_side=20.0,
                tol=1e-3,
                rmsd_max=0.05,
            )
            is None
        )

        # Slightly broken oct with rmsd_max tightened below perturbation -> discard
        oct_pt6 = _octahedron_pt6()
        rng = np.random.default_rng(9)
        perturbed = oct_pt6.copy()
        perturbed.set_positions(
            perturbed.get_positions()
            + rng.normal(scale=0.04, size=perturbed.positions.shape)
        )
        assert (
            rescue_exact_seed_for_point_group(
                perturbed,
                "Oh",
                composition=["Pt"] * 6,
                cell_side=20.0,
                tol=1e-3,
                rmsd_max=0.005,
            )
            is None
        )


class TestSymmetricSeedGrowth:
    """Case 2: symmetric seeds grow in Wyckoff orbits; large wrong seeds are discarded."""

    @pytest.mark.parametrize(
        "seed_fn,target_comp,target_pg",
        [
            (_c2v_pt4_butterfly, ["Pt"] * 6, "C2v"),
            (_c2v_pt4_butterfly, ["Pt"] * 8, "C2v"),
            (_tetrahedron_pt4, ["Pt"] * 4 + ["C"], "Td"),
            (_tetrahedron_pt4, ["Pt"] * 8, "Td"),
            (_octahedron_pt6, ["Pt"] * 7, "Oh"),
            (_octahedron_pt6, ["Pt"] * 13, "Oh"),
            (_c2v_pt2au2, ["Pt"] * 4 + ["Au"] * 2, "C2v"),
        ],
    )
    def test_symmetric_seed_grows_in_wyckoff_orbits(
        self, seed_fn, target_comp: list[str], target_pg: str, rng: Generator
    ) -> None:
        seed = seed_fn()
        # Randomly rotate input seed to verify alignment works from arbitrary frame.
        seed.set_positions(seed.get_positions() @ random_rotation_matrix(rng).T)

        grown = grow_from_seed(
            seed,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=24.0,
            rng=rng,
            target_point_group=target_pg,
            symmetry_tol=_TOL,
        )
        assert grown is not None
        assert_cluster_valid(grown, target_comp)
        assert cluster_passes_ga_blmin(grown, 0.7)
        assert_has_point_group(
            grown, target_pg, tol=_TOL, use_known_higher_groups=False
        )

    def test_slightly_broken_seed_snaps_and_grows(self, rng: Generator) -> None:
        seed = _c2v_pt4_butterfly()
        seed.set_positions(
            seed.get_positions() + rng.normal(scale=0.01, size=seed.positions.shape)
        )
        assert analyze_cluster_symmetry(seed, tol=1e-3).point_group == "C1"

        grown = grow_from_seed(
            seed,
            target_composition=["Pt"] * 6,
            placement_radius_scaling=1.0,
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        )
        assert grown is not None
        assert_cluster_valid(grown, ["Pt"] * 6)
        assert_has_point_group(grown, "C2v", tol=1e-3, use_known_higher_groups=False)

    @pytest.mark.parametrize("target_pg", ["C2v", "Td"])
    def test_large_wrong_symmetry_seed_discarded(
        self, target_pg: str, rng: Generator
    ) -> None:
        c1_pt7 = _asymmetric_c1_pt(7)
        result = grow_from_seed(
            c1_pt7,
            target_composition=["Pt"] * 8,
            placement_radius_scaling=1.0,
            cell_side=24.0,
            rng=rng,
            target_point_group=target_pg,
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        )
        assert result is None


class TestCosetReplicationAndHeterogeneousCombination:
    """Case 3: small wrong-symmetry seeds rescued via cosets; compatible combos align."""

    def test_dimer_pt2_coset_replicated_into_c2v_pt8_preserving_bond(
        self, rng: Generator
    ) -> None:
        d_eq = 2.48
        dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [d_eq, 0.0, 0.0]])
        out = combine_and_grow(
            [dimer],
            target_composition=["Pt"] * 8,
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=_TOL,
        )
        assert out is not None
        assert_cluster_valid(out, ["Pt"] * 8)
        assert cluster_passes_ga_blmin(out, 0.7)
        assert_has_point_group(out, "C2v", tol=_TOL, use_known_higher_groups=False)
        # Relaxed dimer equilibrium bond length must appear rigidly in the result (4 copies).
        dists = pdist(out.get_positions())
        assert np.sum(np.isclose(dists, d_eq, atol=1e-3)) >= 4

    def test_cs_pt4_coset_replicated_into_c2v_pt8(self, rng: Generator) -> None:
        cs4 = _cs_pt4()
        assert analyze_cluster_symmetry(cs4, tol=_TOL).point_group == "Cs"

        out = combine_and_grow(
            [cs4],
            target_composition=["Pt"] * 8,
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=_TOL,
        )
        assert out is not None
        assert_cluster_valid(out, ["Pt"] * 8)
        assert cluster_passes_ga_blmin(out, 0.7)
        assert_has_point_group(out, "C2v", tol=_TOL, use_known_higher_groups=False)

    def test_partial_coset_plus_wyckoff_completion(self, rng: Generator) -> None:
        # C1/dimer Pt2 replicated k=4 in C2v (=8 atoms) + 1 remaining atom on 1a -> Pt9
        dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.52, 0.0, 0.0]])
        out_pt9 = combine_and_grow(
            [dimer],
            target_composition=["Pt"] * 9,
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=_TOL,
        )
        assert out_pt9 is not None
        assert_cluster_valid(out_pt9, ["Pt"] * 9)
        assert_has_point_group(out_pt9, "C2v", tol=_TOL, use_known_higher_groups=False)

        # C3v Pt3 replicated k=4 on Td 4a (=12 atoms) + 1 origin atom -> Td Pt13
        tri = _c3v_pt3()
        out_td13 = assemble_symmetric_seeds(
            [
                (
                    tri,
                    SymmetricSeedRole(
                        kind="coset",
                        site_label="4a",
                        site_symmetry="C3v",
                        multiplicity=4,
                    ),
                )
            ],
            target_composition=["Pt"] * 13,
            point_group="Td",
            rng=rng,
            cell_side=26.0,
            tol=_TOL,
        )
        assert out_td13 is not None
        assert_cluster_valid(out_td13, ["Pt"] * 13)
        assert_has_point_group(out_td13, "Td", tol=_TOL, use_known_higher_groups=False)

    def test_heterogeneous_compatible_combination_succeeds(
        self, rng: Generator
    ) -> None:
        # C2v Pt4 (centered) + C2v Au3 (centered along polar z axis) -> C2v Pt4Au3
        pt4 = _c2v_pt4_butterfly()
        au3 = Atoms(
            "Au3",
            positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 2.2], [-1.4, 0.0, 2.2]],
        )
        out_polar = combine_seeds(
            [pt4, au3],
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=_TOL,
        )
        assert out_polar is not None
        assert_cluster_valid(out_polar, ["Pt"] * 4 + ["Au"] * 3)
        assert_has_point_group(
            out_polar, "C2v", tol=_TOL, use_known_higher_groups=False
        )

        # C2v Pt4 (centered) + Au2 (coset k=2 on 2a/2b) -> C2v Pt4Au4
        au2 = Atoms("Au2", positions=[[0.0, 0.0, 0.0], [2.65, 0.0, 0.0]])
        out_mixed = combine_and_grow(
            [pt4, au2],
            target_composition=["Pt"] * 4 + ["Au"] * 4,
            cell_side=24.0,
            rng=rng,
            target_point_group="C2v",
            symmetry_tol=_TOL,
        )
        assert out_mixed is not None
        assert_cluster_valid(out_mixed, ["Pt"] * 4 + ["Au"] * 4)
        assert_has_point_group(
            out_mixed, "C2v", tol=_TOL, use_known_higher_groups=False
        )

    def test_incompatible_asymmetric_pair_discarded(self, rng: Generator) -> None:
        s1 = _asymmetric_c1_pt(5, seed=11)
        s2 = _asymmetric_c1_pt(4, seed=23)
        assert (
            combine_seeds(
                [s1, s2],
                cell_side=24.0,
                rng=rng,
                target_point_group="C2v",
                symmetry_tol=1e-3,
            )
            is None
        )


class TestEndToEndSymmetricBatchInitWithDB:
    """End-to-end DB discovery + plan_batch_initialization + create_initial_cluster_batch."""

    def test_db_screening_and_batch_reproducibility(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        # Populate prior-search DBs:
        # - Pt2: relaxed dimer (eligible for C2v coset k=4)
        # - Pt4: Cs seed (eligible for C2v coset k=2) + C2v butterfly (centered)
        # - Pt7: genuinely wrong C1 seed (must be discarded!)
        # - Pt8: 1 C1 wrong-symmetry (discarded) + 1 near-C2v (rescued!)
        _write_seed_db(
            tmp_path / "Pt2_searches" / "minima.db",
            [(-3.0, Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.50, 0.0, 0.0]]))],
        )
        _write_seed_db(
            tmp_path / "Pt4_searches" / "minima.db",
            [(-8.0, _cs_pt4()), (-7.5, _c2v_pt4_butterfly())],
        )
        _write_seed_db(
            tmp_path / "Pt7_searches" / "minima.db",
            [(-15.0, _asymmetric_c1_pt(7))],
        )
        # Exact analytical C2v Pt8 (two staggered butterfly layers along z)
        c2v_pt8_exact = Atoms(
            "Pt8",
            positions=[
                [1.35, 0.0, 1.30],
                [-1.35, 0.0, 1.30],
                [0.0, 1.35, 0.0],
                [0.0, -1.35, 0.0],
                [1.35, 0.0, -1.30],
                [-1.35, 0.0, -1.30],
                [0.0, 1.95, 2.15],
                [0.0, -1.95, 2.15],
            ],
        )
        near_c2v_pt8 = c2v_pt8_exact.copy()
        near_c2v_pt8.set_positions(
            near_c2v_pt8.get_positions()
            + np.random.default_rng(13).normal(
                scale=0.001, size=near_c2v_pt8.positions.shape
            )
        )
        assert analyze_cluster_symmetry(near_c2v_pt8, tol=1e-3).point_group == "C1"
        _write_seed_db(
            tmp_path / "Pt8_searches" / "minima.db",
            [
                (-19.0, _asymmetric_c1_pt(8, seed=31)),
                (-18.5, near_c2v_pt8),
            ],
        )

        comp = ["Pt"] * 8
        plan_rng = np.random.default_rng(123)
        plan = plan_batch_initialization(
            comp,
            n_structures=12,
            rng=plan_rng,
            previous_search_glob="*_searches/*.db",
            mode="smart",
            target_point_group="C2v",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
            verbosity=0,
        )

        # Verify screening results
        assert "Pt8" in plan.exact_candidates
        assert len(plan.exact_candidates["Pt8"]) == 1  # C1 discarded, near-C2v rescued
        bucket_formulas = {formula for formula, _role in plan.symmetric_seed_buckets}
        assert "Pt7" not in bucket_formulas  # large C1 seed discarded
        assert "Pt2" in bucket_formulas  # dimer rescued for coset replication
        assert "Pt4" in bucket_formulas  # Cs / C2v seeds rescued
        assert len(plan.symmetric_seed_plans) > 0

        # Run batch with n_jobs=1 and n_jobs=2 using paired RNGs and the verified plan.
        rng1, rng2 = create_paired_rngs(2026)
        batch1 = create_initial_cluster_batch(
            comp,
            n_structures=12,
            rng=rng1,
            previous_search_glob="*_searches/*.db",
            mode="smart",
            n_jobs=1,
            plan=plan,
            target_point_group="C2v",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
            verbosity=0,
        )
        batch2 = create_initial_cluster_batch(
            comp,
            n_structures=12,
            rng=rng2,
            previous_search_glob="*_searches/*.db",
            mode="smart",
            n_jobs=2,
            plan=plan,
            target_point_group="C2v",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
            verbosity=0,
        )

        assert len(batch1) == len(batch2) == 12
        reused_exact_count = 0
        for a1, a2 in zip(batch1, batch2, strict=True):
            assert np.allclose(a1.get_positions(), a2.get_positions())
            assert a1.get_chemical_symbols() == comp
            assert_cluster_valid(a1, comp)
            assert cluster_passes_ga_blmin(a1, 0.7)
            assert_has_point_group(a1, "C2v", tol=1e-3, use_known_higher_groups=False)
            if get_tag(a1, "scgo_reused_from_previous_search"):
                reused_exact_count += 1
        assert reused_exact_count >= 1


def test_try_symmetric_seed_growth_avoids_duplicate_centrosymmetric_centered_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Centrosymmetric centered (k, k) combos never pick duplicate [A, A] seeds."""
    from scgo.initialization.initializers import _try_symmetric_seed_growth
    from scgo.symmetry import seed_symmetry as ss_mod

    pt6_a, pt6_b = _octahedron_pt6(bond=2.72), _octahedron_pt6(bond=3.10)
    role = SymmetricSeedRole(kind="centered", site_symmetry="Oh", multiplicity=1)
    key = ("Pt6", role)
    recorded_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    monkeypatch.setattr(
        ss_mod,
        "assemble_symmetric_seeds",
        lambda specs, *_a, **_kw: recorded_pairs.append(
            (specs[0][0].get_positions(), specs[1][0].get_positions())
        ),
    )
    cand_a = ScreenedSeedCandidate("Pt6", -10.0, pt6_a, role)
    cand_b = ScreenedSeedCandidate("Pt6", -9.0, pt6_b, role)
    assert (
        _try_symmetric_seed_growth(
            ["Pt"] * 12,
            24.0,
            np.random.default_rng(1),
            0.7,
            1.2,
            {key: [cand_a]},
            [(key, key)],
            "Oh",
            1e-2,
            0.05,
        )
        is None
    )
    assert recorded_pairs == []

    _try_symmetric_seed_growth(
        ["Pt"] * 12,
        24.0,
        np.random.default_rng(2),
        0.7,
        1.2,
        {key: [cand_a, cand_b]},
        [(key, key)],
        "Oh",
        1e-2,
        0.05,
    )
    assert len(recorded_pairs) >= 2
    assert all(not np.allclose(p1, p2) for p1, p2 in recorded_pairs)


def test_combine_seeds_symmetric_coset_replication_without_target_composition() -> None:
    """Identical or rotated isometric seeds collapse for coset replication when target_composition is None."""
    from scgo.utils.geometry_math import rotation_matrix_axis_angle

    rot = rotation_matrix_axis_angle(np.array([0.3, 1.0, 0.2]), 1.1)
    for seed_atoms, pg, n_exp, seed in (
        (Atoms("Pt2", positions=[[-1.325, 0, 0], [1.325, 0, 0]]), "D2h", 4, 11),
        (Atoms("Pt3", positions=[[0, 0, 0], [2.6, 0, 0], [0.8, 2.3, 0]]), "Ci", 6, 12),
    ):
        rotated = Atoms(
            seed_atoms.get_chemical_symbols(),
            positions=seed_atoms.get_positions() @ rot.T,
        )
        out = combine_seeds_symmetric(
            [seed_atoms, rotated],
            pg,
            cell_side=20.0,
            rng=np.random.default_rng(seed),
            target_composition=None,
            tol=1e-2,
        )
        assert out is not None and len(out) == n_exp
        assert_cluster_valid(out, ["Pt"] * n_exp)
        assert_has_point_group(out, pg, tol=1e-2, use_known_higher_groups=False)


def test_same_centered_seed_rotation_and_permutation_invariant() -> None:
    """_same_centered_seed identifies rotated and atom-permuted copies as identical."""
    from scgo.symmetry.seed_symmetry import _same_centered_seed
    from scgo.utils.geometry_math import rotation_matrix_axis_angle

    base = _octahedron_pt6(bond=2.72)
    rot = rotation_matrix_axis_angle(np.array([1.0, 2.0, -0.5]), 0.9)
    rotated_permuted = Atoms(
        base.get_chemical_symbols(),
        positions=(base.get_positions() @ rot.T)[[3, 0, 5, 2, 1, 4]],
    )
    assert _same_centered_seed(base, rotated_permuted)
    assert not _same_centered_seed(base, _octahedron_pt6(bond=3.10))


def test_combine_seeds_symmetric_accepts_exact_size_centered_seed() -> None:
    """combine_seeds_symmetric allows exact-size centered seeds when allow_growth=False."""
    pt6 = _octahedron_pt6(bond=2.72)
    out = combine_seeds_symmetric(
        [pt6],
        "Oh",
        cell_side=20.0,
        rng=np.random.default_rng(7),
        target_composition=["Pt"] * 6,
        tol=1e-2,
    )
    assert out is not None and len(out) == 6
    assert_cluster_valid(out, ["Pt"] * 6)
    assert_has_point_group(out, "Oh", tol=1e-2, use_known_higher_groups=False)


def test_screen_sub_candidates_enforces_blmin_steric_floor() -> None:
    """Sub-seed screening enforces resolve_steric_floor(min_distance_factor, blmin_ratio)."""
    from scgo.symmetry.seed_symmetry import screen_sub_candidates_for_point_group

    # Slightly perturbed tight Pt6 octahedron (bond=1.6 Å < 0.7 * 2.72 = 1.904 Å,
    # > 0.4 * 2.72 = 1.088 Å) must be snapped and rejected when blmin_ratio=0.7.
    tight = _octahedron_pt6(bond=1.60)
    tight.positions[0, 0] += 0.01  # forces _snap_and_validate_seed path
    buckets_strict, _ = screen_sub_candidates_for_point_group(
        {"Pt6": [(-10.0, tight)]},
        ["Pt"] * 12,
        "Oh",
        tol=1e-3,
        rmsd_max=0.05,
        min_distance_factor=0.4,
        blmin_ratio=0.7,
    )
    assert buckets_strict == {}

    buckets_loose, _ = screen_sub_candidates_for_point_group(
        {"Pt6": [(-10.0, tight)]},
        ["Pt"] * 12,
        "Oh",
        tol=1e-3,
        rmsd_max=0.05,
        min_distance_factor=0.4,
        blmin_ratio=None,
    )
    assert buckets_loose


def test_orient_linear_seed_idealizes_noisy_dinfh_and_combine_validates_pg_on_empty() -> (
    None
):
    """_orient_linear_seed_for_stabilizer idealizes noisy Dinfh to strict tol; empty combine validates pg."""
    from scgo.exceptions import SCGOValidationError
    from scgo.symmetry._frames import verify_positions_invariant_under_ops
    from scgo.symmetry.seed_symmetry import (
        _cotton_group_data,
        _orient_linear_seed_for_stabilizer,
    )

    # Noisy Dinfh Pt3 (slightly off-axis & slightly asymmetric bond lengths within tol=2e-2).
    noisy_pt3 = Atoms(
        "Pt3",
        positions=[
            [-2.503, 0.004, -0.003],
            [0.002, -0.004, 0.002],
            [2.501, 0.0, 0.001],
        ],
    )
    gdata = _cotton_group_data("C2v")
    oriented = _orient_linear_seed_for_stabilizer(
        noisy_pt3,
        "Dinfh",
        "C2v",
        gdata.ops,
        tol=2e-2,
        rng=np.random.default_rng(0),
    )
    assert oriented is not None
    assert verify_positions_invariant_under_ops(
        [78, 78, 78], oriented, gdata.ops, tol=1e-10
    )

    with pytest.raises(SCGOValidationError, match="point-group"):
        combine_seeds_symmetric([], "not_a_real_pg", 15.0, np.random.default_rng(0))


def test_origin_occupied_seed_excludes_zero_dof_sites_before_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a seed occupies the origin, dof == 0 sites are excluded before plan sampling."""
    from scgo.symmetry import seed_symmetry as ss_mod

    seen_dofs: list[list[int]] = []
    real_sampler = ss_mod._get_or_sample_wyckoff_plans

    def _spy_sampler(pg: str, raw_sites, zs, rng, **kwargs):
        seen_dofs.append([int(s.degrees_of_freedom) for s in raw_sites])
        return real_sampler(pg, raw_sites, zs, rng, **kwargs)

    monkeypatch.setattr(ss_mod, "_get_or_sample_wyckoff_plans", _spy_sampler)

    # Pt7 centered Oh (1 center + 6 octahedron vertices) grown to Pt13 Oh.
    pt6 = _octahedron_pt6(bond=2.72)
    pt7 = pt6 + Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    role = SymmetricSeedRole(
        kind="centered", site_symmetry="Oh", multiplicity=1, occupies_origin=True
    )
    ss_mod.assemble_symmetric_seeds(
        [(pt7, role)],
        ["Pt"] * 13,
        "Oh",
        cell_side=20.0,
        rng=np.random.default_rng(11),
        tol=1e-2,
        max_trials=2,
    )
    assert seen_dofs
    assert all(0 not in dofs for dofs in seen_dofs)
