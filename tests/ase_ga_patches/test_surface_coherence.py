"""Tests verifying that mutations and crossover are valid for both
gas-phase and surface-supported nanoparticles.

Key invariants checked:
- Slab atom positions are never modified by any operator.
- `.center()` is only applied to gas-phase (empty-slab) clusters.
- `atoms_too_close_two_sets` is checked for surface systems.
- Operators return valid slab+top composites with correct atom count.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import atoms_too_close_two_sets

from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
from scgo.ase_ga_patches.mutations import (
    AnisotropicRattleMutation,
    BreathingMutation,
    FlatteningMutation,
    InPlaneSlideMutation,
    MirrorMutation,
    RattleMutation,
    RotationalMutation,
)
from tests.helpers import blmin_for_atoms, build_pt111_slab

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_surface_system(
    n_adsorbate: int = 3, seed: int = 0
) -> tuple[Atoms, Atoms, int, int, dict[Any, float]]:
    """Create a small slab + adsorbate system for testing.

    Returns (combined, slab, n_slab, n_top, blmin).
    """
    rng = np.random.default_rng(seed)
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=8.0)
    n_slab = len(slab)

    # Place Cu adsorbate atoms well above the slab
    slab_zmax = slab.positions[:, 2].max()
    ads_positions = []
    for i in range(n_adsorbate):
        x = rng.uniform(1.0, slab.cell[0, 0] - 1.0)
        y = rng.uniform(1.0, slab.cell[1, 1] - 1.0)
        z = slab_zmax + 2.0 + i * 2.5
        ads_positions.append([x, y, z])

    adsorbate = Atoms(
        "Cu" * n_adsorbate,
        positions=ads_positions,
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = slab + adsorbate
    return combined, slab, n_slab, n_adsorbate, blmin_for_atoms(combined, ratio=0.5)


def _make_gas_phase_cluster(seed: int = 0) -> tuple[Atoms, dict[Any, float]]:
    """Create a small gas-phase cluster for testing.

    Returns (atoms, blmin).
    """
    rng = np.random.default_rng(seed)
    base_positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
            [1.25, 0.721, 2.357],
        ],
        dtype=float,
    )
    perturbation = (
        rng.uniform(-0.05, 0.05, size=base_positions.shape)
        if seed
        else np.zeros_like(base_positions)
    )
    atoms = Atoms("Pt4", positions=base_positions + perturbation)
    atoms.set_cell([10, 10, 10])
    atoms.set_pbc(False)
    return atoms, blmin_for_atoms(atoms, ratio=0.7)


# ---------------------------------------------------------------------------
# 1. Slab positions are never modified by any mutation
# ---------------------------------------------------------------------------
class TestSlabPositionsPreserved:
    """Every mutation must return slab + top where slab positions are
    identical to the input slab positions."""

    @pytest.fixture
    def surface_system(self) -> tuple[Atoms, Atoms, int, int, dict[Any, float]]:
        return _make_surface_system(n_adsorbate=3, seed=42)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize(
        ("op_cls", "kwargs", "max_attempts", "tagged_rot"),
        [
            pytest.param(
                RattleMutation,
                {"rattle_strength": 0.8, "rattle_prop": 0.6, "test_dist_to_slab": True},
                None,
                False,
                id="rattle",
            ),
            pytest.param(
                AnisotropicRattleMutation,
                {"test_dist_to_slab": True},
                None,
                False,
                id="anisotropic",
            ),
            pytest.param(MirrorMutation, {}, None, False, id="mirror"),
            pytest.param(
                RotationalMutation,
                {"fraction": 1.0, "min_angle": 0.5, "test_dist_to_slab": True},
                None,
                True,
                id="rotational",
            ),
            pytest.param(
                FlatteningMutation,
                {"thickness_factor": 1.0, "test_dist_to_slab": True},
                2,
                False,
                id="flattening",
            ),
            pytest.param(
                BreathingMutation,
                {"scale_min": 0.85, "scale_max": 1.15, "test_dist_to_slab": True},
                5,
                False,
                id="breathing",
            ),
            pytest.param(
                InPlaneSlideMutation,
                {"surface_normal_axis": 2, "max_displacement": 1.0},
                12,
                False,
                id="in_plane_slide",
            ),
        ],
    )
    def test_mutation_preserves_slab(
        self,
        surface_system: tuple[Atoms, Atoms, int, int, dict[Any, float]],
        seed: int,
        op_cls: type,
        kwargs: dict[str, Any],
        max_attempts: int | None,
        tagged_rot: bool,
    ) -> None:
        if tagged_rot:
            combined, slab, n_slab, n_top, blmin = _make_surface_system(4, seed + 100)
            combined.set_tags([0] * n_slab + [1, 1, 2, 2])
        else:
            combined, slab, n_slab, n_top, blmin = surface_system
        mut = op_cls(
            blmin,
            n_top=n_top,
            system_type="surface_cluster",
            rng=np.random.default_rng(seed),
            **kwargs,
        )
        result = mut.mutate(combined)
        assert result is not None
        assert len(result) == len(combined)
        assert np.allclose(result.positions[:n_slab], slab.positions)
        assert not np.allclose(result.positions[n_slab:], combined.positions[n_slab:])
        assert not atoms_too_close_two_sets(slab, result[n_slab:], blmin)
        if max_attempts is not None:
            assert mut.last_attempt_count <= max_attempts

    def test_breathing_rejects_lateral_mic_slab_clash(self) -> None:
        """n_top=2 breathing must reject lateral PBC slab clash while open-PBC control succeeds."""
        cell = np.diag([10.0, 10.0, 8.0])
        pbc = [True, True, False]
        slab = Atoms("Au", positions=[[0.1, 5.0, 5.0]], cell=cell, pbc=pbc)
        ads = Atoms(
            "Pt2", positions=[[9.7, 3.8, 6.2], [9.7, 6.2, 6.2]], cell=cell, pbc=pbc
        )
        blmin = {(78, 78): 1.8, (78, 79): 4.5, (79, 78): 4.5, (79, 79): 1.8}
        assert atoms_too_close_two_sets(slab, ads, blmin)
        open_slab, open_ads = slab.copy(), ads.copy()
        open_slab.pbc = open_ads.pbc = False
        assert not atoms_too_close_two_sets(open_slab, open_ads, blmin)
        mut_pbc = BreathingMutation(
            blmin,
            2,
            system_type="surface_cluster",
            test_dist_to_slab=True,
            surface_normal_axis=2,
            rng=np.random.default_rng(0),
            max_inner_attempts=20,
        )
        assert mut_pbc.mutate(slab + ads) is None
        mut_open = BreathingMutation(
            blmin,
            2,
            system_type="surface_cluster",
            test_dist_to_slab=True,
            surface_normal_axis=2,
            rng=np.random.default_rng(0),
            max_inner_attempts=20,
        )
        assert mut_open.mutate(open_slab + open_ads) is not None


# ---------------------------------------------------------------------------
# 2. `.center()` is NOT applied to surface-system adsorbates
# ---------------------------------------------------------------------------
class TestNoCenteringOnSurfaceSystems:
    """For surface systems, `.center()` must NOT be called on the top
    fragment, as it would destroy positions relative to the slab."""

    def test_rotational_no_centering_on_surface(self) -> None:
        """RotationalMutation with a slab must not center the adsorbate."""
        combined, slab, n_slab, n_top, blmin = _make_surface_system(
            n_adsorbate=4, seed=77
        )
        tags = [0] * n_slab + [1, 1, 2, 2]
        combined.set_tags(tags)

        # Run many mutations and verify none center the adsorbate in the cell
        cell_center = np.diag(combined.cell) / 2.0
        centered_count = 0
        trials = 0
        for seed in range(30):
            mut = RotationalMutation(
                blmin,
                system_type="surface_cluster",
                n_top=n_top,
                fraction=1.0,
                min_angle=0.5,
                test_dist_to_slab=True,
                rng=np.random.default_rng(seed),
            )
            result = mut.mutate(combined)
            if result is not None:
                trials += 1
                top_cm = np.mean(result.positions[n_slab:], axis=0)
                # If centered, the top CM would be near the cell center.
                # The original top CM is above the slab, not at cell center.
                if np.linalg.norm(top_cm - cell_center) < 1.0:
                    centered_count += 1

        # Surface mutations preserve adsorbate height above the slab rather than centering
        assert trials > 0, "No successful mutations to test"
        assert centered_count == 0, (
            f"{centered_count}/{trials} mutations centered the adsorbate "
            f"(should be 0 for surface systems)"
        )

    def test_flattening_no_centering_on_surface(self) -> None:
        """FlatteningMutation with a slab must not center the adsorbate."""
        combined, slab, n_slab, n_top, blmin = _make_surface_system(
            n_adsorbate=3, seed=88
        )

        cell_center = np.diag(combined.cell) / 2.0
        for seed in range(5):
            mut = FlatteningMutation(
                blmin,
                n_top,
                thickness_factor=1.0,
                test_dist_to_slab=True,
                system_type="surface_cluster",
                rng=np.random.default_rng(seed),
            )
            result = mut.mutate(combined)
            assert result is not None
            top_cm = np.mean(result.positions[n_slab:], axis=0)
            assert np.linalg.norm(top_cm - cell_center) >= 1.0
            assert mut.last_attempt_count <= 2


# ---------------------------------------------------------------------------
# 3. Gas-phase clusters are centered in the simulation cell
# ---------------------------------------------------------------------------
class TestGasPhaseCenteringPreserved:
    """Gas-phase clusters (empty slab) are centered in the cell after mutation."""

    def test_rotational_centers_gas_phase(self) -> None:
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2.5, 0, 0], [5.0, 0, 0], [7.5, 0, 0]],
            tags=[0, 0, 1, 1],
        )
        atoms.set_cell([20, 20, 20])
        atoms.set_pbc(False)
        blmin = {(78, 78): 0.1}
        mut = RotationalMutation(
            blmin,
            n_top=4,
            fraction=1.0,
            min_angle=0.5,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=np.random.default_rng(42),
        )
        result = mut.mutate(atoms)
        assert result is not None
        # After centering, the center of mass should be near the cell center
        cm = np.mean(result.positions, axis=0)
        cell_center = np.array([10.0, 10.0, 10.0])
        assert np.linalg.norm(cm - cell_center) < 2.0

    def test_flattening_centers_gas_phase(self) -> None:
        atoms, blmin = _make_gas_phase_cluster()
        mut = FlatteningMutation(
            blmin,
            n_top=4,
            thickness_factor=1.0,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=np.random.default_rng(42),
        )
        result = mut.mutate(atoms)
        assert result is not None
        cm = np.mean(result.positions, axis=0)
        cell_center = np.array([5.0, 5.0, 5.0])
        assert np.linalg.norm(cm - cell_center) < 2.0


# ---------------------------------------------------------------------------
# 4. CutAndSplicePairing preserves slab for surface systems
# ---------------------------------------------------------------------------
class TestCutAndSpliceSurfaceCoherence:
    def test_pairing_preserves_slab_positions(self) -> None:
        combined, slab, n_slab, n_top, blmin = _make_surface_system(
            n_adsorbate=3, seed=0
        )
        combined2, _, _, _, _ = _make_surface_system(n_adsorbate=3, seed=1)

        pairing = CutAndSplicePairing(
            slab,
            n_top,
            blmin,
            test_dist_to_slab=True,
            system_type="surface_cluster",
            rng=np.random.default_rng(42),
        )

        for seed in range(5):
            pairing.rng = np.random.default_rng(seed)
            child = pairing.cross(combined, combined2)
            assert child is not None
            assert len(child) == len(combined)
            assert np.allclose(child.positions[:n_slab], slab.positions)
            assert pairing.last_attempt_count <= 5

    def test_pairing_gas_phase_centers(self) -> None:
        atoms1, blmin = _make_gas_phase_cluster(seed=0)
        atoms2, _ = _make_gas_phase_cluster(seed=1)
        assert not np.allclose(atoms1.positions, atoms2.positions)
        # Gas-phase: empty slab
        empty_slab = Atoms(cell=atoms1.cell, pbc=atoms1.pbc)
        pairing = CutAndSplicePairing(
            empty_slab,
            len(atoms1),
            blmin,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=np.random.default_rng(42),
        )

        for seed in range(5):
            pairing.rng = np.random.default_rng(seed)
            child = pairing.cross(atoms1, atoms2)
            assert child is not None
            cm = np.mean(child.positions, axis=0)
            cell_center = np.diag(child.cell) / 2.0
            assert np.linalg.norm(cm - cell_center) < 3.0
            assert pairing.last_attempt_count <= 2


# ---------------------------------------------------------------------------
# 5. InPlaneSlideMutation only displaces in-plane axes
# ---------------------------------------------------------------------------
class TestInPlaneSlideAxes:
    """InPlaneSlideMutation displaces along axes 0 and 1 (for normal=2),
    leaving the normal-axis coordinate unchanged."""

    def test_normal_axis_unchanged(self) -> None:
        combined, slab, n_slab, n_top, blmin = _make_surface_system(
            n_adsorbate=2, seed=10
        )
        original_z = combined.positions[n_slab:, 2].copy()

        mut = InPlaneSlideMutation(
            blmin,
            n_top,
            surface_normal_axis=2,
            max_displacement=1.0,
            system_type="surface_cluster",
            rng=np.random.default_rng(42),
        )
        result = mut.mutate(combined)
        assert result is not None
        assert np.allclose(result.positions[:n_slab], slab.positions)
        result_z = result.positions[n_slab:, 2]
        assert np.allclose(result_z, original_z), (
            "InPlaneSlideMutation moved atoms along the surface normal"
        )
        assert (
            np.linalg.norm(
                result.positions[n_slab:, :2] - combined.positions[n_slab:, :2]
            )
            > 1e-3
        )

    def test_rejects_periodic_lattice_vector_identity_shift(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A full lattice-vector shift under PBC is an identity move and must be rejected."""
        combined, slab, _n_slab, n_top, blmin = _make_surface_system(
            n_adsorbate=2, seed=10
        )
        mut = InPlaneSlideMutation(
            blmin,
            n_top,
            surface_normal_axis=2,
            max_displacement=float(np.linalg.norm(slab.cell[0])),
            system_type="surface_cluster",
            max_inner_attempts=1,
            rng=np.random.default_rng(0),
        )
        monkeypatch.setattr(
            mut,
            "_candidate_shift_vectors",
            lambda *_a, **_k: [np.asarray(slab.cell[0], dtype=float)],
        )
        assert mut.mutate(combined) is None
