"""Targeted CPU regressions for constrained vibrational spectra, NEB prescreening, and GO+TS campaigns."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLengths
from scipy.spatial.transform import Rotation

from scgo import run_go_ts_campaign
from scgo.exceptions import SCGOValidationError
from scgo.param_presets import get_testing_params, get_ts_search_params
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.constraints import attach_slab_constraints_from_surface_config
from scgo.surface.pbc import normalize_slab_pbc
from scgo.ts_search.neb_surface import (
    _mobile_hessian_indices,
    constrained_vibrational_spectrum,
    finite_difference_hessian,
)
from scgo.ts_search.transition_state import (
    interpolate_path,
    validate_initial_neb_path,
)
from scgo.ts_search.transition_state_io import select_structure_pairs
from scgo.ts_search.transition_state_run import _prioritize_adsorbate_pairs_by_idpp
from scgo.utils.helpers import is_true_minimum
from scgo.utils.ts_runner_kwargs import NebRunConfig


class _TriatomicValenceCalc(Calculator):
    """Exact rotation/translation-invariant valence PES for linear vs saddle triatomics.

    ``E = 0.5 * k_r * ((r01 - r0)^2 + (r12 - r0)^2) + 0.5 * k_bend * (pi - theta)^2``
    where ``theta`` is the ``0 - 1 - 2`` bond angle (``theta = pi`` at linearity).
    For ``k_bend > 0`` the linear geometry is a true minimum with ``3N - 5 = 4``
    positive modes; for ``k_bend < 0`` the linear geometry has two degenerate
    orthogonal bending instabilities (a rank-2 saddle: ``n_imaginary_modes == 2``).
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self, *, r0: float = 1.16, k_r: float = 18.0, k_bend: float = 2.5
    ) -> None:
        super().__init__()
        self.r0 = float(r0)
        self.k_r = float(k_r)
        self.k_bend = float(k_bend)

    def _energy_only(self, pos: np.ndarray) -> float:
        u = pos[0] - pos[1]
        v = pos[2] - pos[1]
        ru = float(np.linalg.norm(u))
        rv = float(np.linalg.norm(v))
        # Near linearity, pi - theta = 2 * asin(||u/|u| + v/|v||| / 2); exact & smooth!
        eu = u / ru
        ev = v / rv
        s = float(np.linalg.norm(eu + ev))
        alpha = 2.0 * float(np.arcsin(np.clip(0.5 * s, 0.0, 1.0)))
        return 0.5 * self.k_r * ((ru - self.r0) ** 2 + (rv - self.r0) ** 2) + (
            0.5 * self.k_bend * alpha * alpha
        )

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        if properties is None:
            properties = ["energy", "forces"]
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        e0 = self._energy_only(pos)
        forces = np.zeros_like(pos)
        eps = 1e-6
        for i in range(len(pos)):
            for c in range(3):
                pp = pos.copy()
                pm = pos.copy()
                pp[i, c] += eps
                pm[i, c] -= eps
                forces[i, c] = -(self._energy_only(pp) - self._energy_only(pm)) / (
                    2.0 * eps
                )
        self.results["energy"] = float(e0)
        self.results["forces"] = forces


def _ase_fd_hessian(atoms: Atoms, calc: Calculator) -> np.ndarray:
    def _force_fn(imgs: list[Atoms]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for img in imgs:
            c = img.copy()
            c.set_constraint([])
            c.calc = calc
            out.append(np.asarray(c.get_forces(), dtype=float))
        return out

    return finite_difference_hessian(atoms, _force_fn, delta=1e-4)


def test_tilted_linear_co2_and_linear_pt3_rank2_saddle_are_rotation_invariant() -> None:
    """Arbitrarily tilted linear CO2 yields 3N-5=4 positive modes; linear Pt3 bending saddle keeps N_imag=2."""
    rot = Rotation.from_euler("zyx", [37.0, -51.0, 23.0], degrees=True).as_matrix()

    # 1. Tilted linear CO2 minimum (+ small numerical micro-bend of 1e-4 A): 4 modes, 0 imaginary.
    co2_pos = np.array([[-1.16, 0.0, 0.0], [0.0, 1e-4, 0.0], [1.16, 0.0, 0.0]]) @ rot.T
    co2 = Atoms("OCO", positions=co2_pos)
    calc_min = _TriatomicValenceCalc(r0=1.16, k_r=22.0, k_bend=3.0)
    co2.calc = calc_min
    h_co2 = _ase_fd_hessian(co2, calc_min)
    spec_co2 = constrained_vibrational_spectrum(co2, h_co2)
    assert spec_co2["freqs_cm"].size == 4
    assert spec_co2["n_imaginary_modes"] == 0
    assert float(np.min(spec_co2["freqs_cm"])) > 100.0
    assert is_true_minimum(co2, calc_min) is True

    # 2. Tilted linear Pt3 with negative bending stiffness: BOTH orthogonal bends remain imaginary (rank-2 saddle)!
    pt3_pos = np.array([[-2.50, 0.0, 0.0], [0.0, 0.0, 0.0], [2.50, 0.0, 0.0]]) @ rot.T
    pt3 = Atoms("Pt3", positions=pt3_pos)
    calc_sad = _TriatomicValenceCalc(r0=2.50, k_r=14.0, k_bend=-2.2)
    h_pt3 = _ase_fd_hessian(pt3, calc_sad)
    spec_pt3 = constrained_vibrational_spectrum(pt3, h_pt3)
    assert spec_pt3["freqs_cm"].size == 4
    assert spec_pt3["n_imaginary_modes"] == 2
    # The two orthogonal bending modes are degenerate under 3D rotation.
    assert spec_pt3["freqs_cm"][0] == pytest.approx(spec_pt3["freqs_cm"][1], rel=1e-3)


def test_mobile_hessian_indices_include_unfrozen_top_slab_layers_on_surface_cluster() -> (
    None
):
    """When ``fix_all_slab_atoms=False``, unfrozen top-layer slab atoms stay active in Hessian DOFs."""
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab)
    n_slab = len(slab)  # 8 atoms (4 bottom fixed + 4 top mobile)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    adatom = Atoms(
        "Pt",
        positions=[[1.0, 1.0, float(slab.positions[:, 2].max()) + 2.1]],
    )
    combined = slab.copy() + adatom
    attach_slab_constraints_from_surface_config(combined, cfg)

    mob = _mobile_hessian_indices(combined, n_slab=n_slab)
    # Bottom 4 slab atoms are in FixAtoms; top 4 slab atoms + 1 cluster atom = 5 mobile Hessian atoms!
    assert len(mob) == 5
    assert 8 in mob

    # Compare against fix_all_slab_atoms=True where all 8 slab atoms are frozen -> only [8].
    cfg_all = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    combined_all = slab.copy() + adatom
    attach_slab_constraints_from_surface_config(combined_all, cfg_all)
    assert _mobile_hessian_indices(combined_all, n_slab=n_slab) == [8]


def test_is_true_minimum_accounts_for_compressed_fixbondlengths_riemannian_curvature() -> (
    None
):
    """Compressed ``FixBondLengths`` on mobile ``OH`` adsorbate passes ``is_true_minimum`` via Riemannian curvature."""

    class _CompressedPtOHCalc(Calculator):
        """Pt fixed at origin; O at z=2.00 (equilibrium), H held at z=2.80 (compressed O-H=0.80 < r0_oh=1.40)."""

        implemented_properties = ["energy", "forces"]

        def calculate(
            self,
            atoms: Atoms | None = None,
            properties: list[str] | None = None,
            system_changes: list[str] = all_changes,
        ) -> None:
            if properties is None:
                properties = ["energy", "forces"]
            super().calculate(atoms, properties, system_changes)
            assert atoms is not None
            pos = np.asarray(atoms.get_positions(), dtype=float)
            # Pt-O harmonic spring at r_pto = 2.00 + lateral x/y harmonic restoring wells on O and H
            v_pto = pos[1] - pos[0]
            r_pto = float(np.linalg.norm(v_pto))
            u_pto = v_pto / max(r_pto, 1e-12)
            v_oh = pos[2] - pos[1]
            r_oh = float(np.linalg.norm(v_oh))
            u_oh = v_oh / max(r_oh, 1e-12)

            k_pto = 12.0
            k_oh = 25.0
            k_lat = 4.0
            dr_pto = r_pto - 2.00
            dr_oh = r_oh - 1.40
            energy = (
                0.5 * k_pto * dr_pto * dr_pto
                + 0.5 * k_oh * dr_oh * dr_oh
                + 0.5 * k_lat * float(np.sum(pos[1:, :2] ** 2))
            )
            forces = np.zeros_like(pos)
            f_pto = k_pto * dr_pto * u_pto
            f_oh = k_oh * dr_oh * u_oh
            forces[0] += f_pto
            forces[1] += (
                -f_pto + f_oh - np.array([k_lat * pos[1, 0], k_lat * pos[1, 1], 0.0])
            )
            forces[2] += -f_oh - np.array([k_lat * pos[2, 0], k_lat * pos[2, 1], 0.0])
            self.results["energy"] = float(energy)
            self.results["forces"] = forces

    atoms = Atoms(
        "PtOH",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.00], [0.0, 0.0, 2.80]],
    )
    atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(1, 2)])])
    calc_comp = _CompressedPtOHCalc()
    atoms.calc = calc_comp
    # Without Riemannian FixBondLengths correction, compressed O-H tension (-18.75 eV/A^2 lateral Euclidean term)
    # produces two spurious imaginary modes; with exact geodesic curvature, all 5 constrained modes are positive!
    assert is_true_minimum(atoms, calc_comp) is True


def test_neb_prescreen_catches_single_adatom_slab_penetration_and_idpp_lifts_slab_clash() -> (
    None
):
    """Single-adatom mobile-to-slab clash is caught by ``validate_initial_neb_path`` and relieved by ``interpolate_path``."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab)
    n_slab = len(slab)
    p_top = slab.positions[0].copy()

    # 1. Direct validate_initial_neb_path on a 3-image band whose midpoint penetrates slab atom 0:
    r_img = slab.copy() + Atoms("Pt", positions=[p_top + np.array([-1.2, 0.0, 2.0])])
    m_img = slab.copy() + Atoms(
        "Pt", positions=[p_top + np.array([0.0, 0.0, 0.25])]
    )  # 0.25 A from slab Pt[0]!
    p_img = slab.copy() + Atoms("Pt", positions=[p_top + np.array([1.2, 0.0, 2.0])])
    with pytest.raises(SCGOValidationError, match="mobile pair"):
        validate_initial_neb_path(
            [r_img, m_img, p_img],
            n_slab=n_slab,
            mic=True,
            system_type="surface_cluster",
        )

    # 2. Linear/IDPP interpolation directly through a protruding surface atom lifts the interior adatom out of clash!
    slab_bump = slab.copy()
    bump_pos = slab_bump.get_positions()
    bump_pos[0, 2] += 1.95
    slab_bump.set_positions(bump_pos)
    ep_a = slab_bump.copy() + Atoms(
        "Pt", positions=[bump_pos[0] + np.array([-2.3, 0.0, 0.0])]
    )
    ep_b = slab_bump.copy() + Atoms(
        "Pt", positions=[bump_pos[0] + np.array([2.3, 0.0, 0.0])]
    )
    band = interpolate_path(
        ep_a,
        ep_b,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=False,
        n_slab=n_slab,
        system_type="surface_cluster",
        verbosity=0,
    )
    # Midpoint would sit right on bump_pos[0] (distance 0.0 A) without include_slab=True relief!
    mid_dist = float(np.linalg.norm(band[2].positions[n_slab] - bump_pos[0]))
    assert mid_dist > 1.50


def test_validate_initial_neb_path_allows_long_adsorbate_hop_under_adsorbate_repositioning() -> (
    None
):
    """Core mismatch limit in ``adsorbate_repositioning`` mode does not reject a long adsorbate hop on a static core."""
    core_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.15],
        ]
    )
    # Adsorbate hops 4.2 A around the Pt4 core while the core moves only 0.05 A!
    r_atoms = Atoms(
        "Pt4O",
        positions=np.vstack([core_pos, [[-1.6, 0.5, 1.0]]]),
    )
    m_atoms = Atoms(
        "Pt4O",
        positions=np.vstack([core_pos + 0.02, [[0.5, 2.8, 2.6]]]),
    )
    p_atoms = Atoms(
        "Pt4O",
        positions=np.vstack([core_pos + 0.04, [[2.6, 0.5, 1.0]]]),
    )
    r_atoms.center(vacuum=6.0)
    shift = r_atoms.positions[0] - core_pos[0]
    m_atoms.set_cell(r_atoms.cell)
    m_atoms.positions += shift
    p_atoms.set_cell(r_atoms.cell)
    p_atoms.positions += shift

    # Explicit tight core mismatch (0.35 A -> 3x = 1.05 A) would fail if compared against 4.2 A O-atom hop,
    # but passes when n_core_mobile=4 separates core vs adsorbate displacement!
    validate_initial_neb_path(
        [r_atoms, m_atoms, p_atoms],
        max_endpoint_mismatch=0.35,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=4,
        ts_target_mode="adsorbate_repositioning",
    )

    # Conversely, if pair_ads_hop_max=0.80 A is set explicitly, the 4.2 A adsorbate hop IS rejected!
    with pytest.raises(SCGOValidationError, match="adsorbate max displacement"):
        validate_initial_neb_path(
            [r_atoms, m_atoms, p_atoms],
            max_endpoint_mismatch=0.35,
            system_type="gas_cluster_adsorbate",
            n_core_mobile=4,
            ts_target_mode="adsorbate_repositioning",
            pair_ads_hop_max=0.80,
        )


def test_prioritize_adsorbate_pairs_backfills_tier1_behind_tier2_and_auto_energy_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_prioritize_adsorbate_pairs_by_idpp`` keeps Tier-2 first and fills remaining ``max_pairs`` slots with Tier-1."""
    import scgo.ts_search.transition_state_run as ts_run_mod

    a0 = Atoms("Pt2O", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [0.0, 0.0, 1.9]])
    a1 = Atoms("Pt2O", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 0.0, 2.2]])
    a2 = Atoms("Pt2O", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [2.6, 0.0, 1.9]])
    for a in (a0, a1, a2):
        a.center(vacuum=5.0)
    minima = [(-10.0, a0), (-9.8, a1), (-9.6, a2)]

    # Verify select_structure_pairs accepts energy_gap_threshold="auto" (0.75 eV for adsorbate_aware=True)
    pairs_auto = select_structure_pairs(
        [(-10.0, a0), (-9.5, a1), (-8.5, a2)],
        energy_gap_threshold="auto",
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        system_type="gas_cluster_adsorbate",
    )
    assert (0, 1) in pairs_auto
    assert (0, 2) not in pairs_auto  # 1.5 eV > 0.75 eV auto adsorbate threshold

    # Stub band builder + single-point energies: pair (0,1) has Tier-2 interior peak; pair (0,2) has Tier-1 endpoint max.
    def _fake_band(atom_i: Atoms, atom_j: Atoms, *_a: Any, **_kw: Any) -> list[Atoms]:
        mid = atom_i.copy()
        mid.positions = 0.5 * (atom_i.positions + atom_j.positions)
        return [atom_i.copy(), mid, atom_j.copy()]

    energy_profiles = iter(
        [
            [-10.0, -9.2, -9.8],  # Tier 2 (interior prominence 0.6 eV)
            [-10.0, -9.7, -9.6],  # Tier 1 (monotone endpoint-max)
        ]
    )

    class _DummyCalc(Calculator):
        implemented_properties = ["energy", "forces"]

    monkeypatch.setattr(ts_run_mod, "_build_validated_neb_band_from_cfg", _fake_band)
    monkeypatch.setattr(
        ts_run_mod,
        "evaluate_neb_image_energies_ase",
        lambda _imgs: next(energy_profiles),
    )

    ts_defs = get_ts_search_params(
        calculator="EMT", system_type="gas_cluster_adsorbate"
    )
    neb_cfg = NebRunConfig(
        neb_n_images=1,
        neb_spring_constant=0.1,
        neb_fmax=0.05,
        neb_steps=20,
        neb_climb=True,
        neb_interpolation_method="linear",
        neb_align_endpoints=True,
        neb_perturb_sigma=0.0,
        neb_interpolation_mic=False,
        neb_tangent_method="improvedtangent",
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=1,
        n_slab=0,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        adsorbate_fragment_lengths=[1],
        max_endpoint_mismatch=2.0,
        neb_prescreen_clash_distance=float(ts_defs["neb_prescreen_clash_distance"]),
        min_saddle_prominence=0.05,
        neb_max_spurious_barrier=8.0,
        layer_cluster_threshold_ang="auto",
        neb_interpolation_bond_tolerance_a=None,
        adsorbate_definition=None,
        connectivity_factor=1.5,
        allow_cluster_fragmentation=False,
        allow_adsorbate_surface_detachment=False,
        enforce_adsorbate_subgraph_integrity=True,
        system_type="gas_cluster_adsorbate",
        surface_config=None,
        torchsim_params=None,
    )

    kept = _prioritize_adsorbate_pairs_by_idpp(
        [(0, 1), (0, 2)],
        minima,
        max_pairs=2,
        calculator=_DummyCalc(),
        neb_cfg=neb_cfg,
        rng=np.random.default_rng(0),
        logger=ts_run_mod.logger,
        verbosity=0,
    )
    # Both pairs must be kept when max_pairs=2 (Tier-2 first, Tier-1 second)!
    assert [(i, j) for i, j, _imgs in kept] == [(0, 1), (0, 2)]
    _ = SinglePointCalculator


def test_run_go_ts_campaign_end_to_end_emt_without_monkeypatching(
    tmp_path: Path,
) -> None:
    """Real non-monkeypatched EMT ``run_go_ts_campaign(['Cu3', 'Cu4'])`` exercises ``_run_go_ts_pipeline``."""
    go_params = get_testing_params()
    go_params["calculator"] = "EMT"
    go_params["optimizer_params"]["bh"]["niter"] = 3
    go_params["optimizer_params"]["bh"]["niter_local_relaxation"] = 15
    go_params["optimizer_params"]["ga"]["niter"] = 1
    go_params["optimizer_params"]["ga"]["population_size"] = 4
    go_params["optimizer_params"]["ga"]["niter_local_relaxation"] = 10
    go_params["optimizer_params"]["ga"]["n_jobs_population_init"] = 1

    ts_params = get_ts_search_params(calculator="EMT", system_type="gas_cluster")
    ts_params["use_torchsim"] = False
    ts_params["use_parallel_neb"] = False
    ts_params["max_pairs"] = 1
    ts_params["neb_n_images"] = 3
    ts_params["neb_steps"] = 10
    ts_params["neb_fmax"] = 0.5

    results = run_go_ts_campaign(
        ["Cu3", "Cu4"],
        go_params=go_params,
        ts_params=ts_params,
        seed=123,
        verbosity=0,
        output_dir=tmp_path / "emt_campaign",
        system_type="gas_cluster",
        log_summary=False,
    )
    assert set(results.keys()) == {"Cu3", "Cu4"}
    for key in ("Cu3", "Cu4"):
        assert results[key]["formula"] == key
        assert len(results[key]["minima_by_formula"][key]) >= 1
        assert isinstance(results[key]["ts_results"], list)
    _ = EMT


def test_constrained_vibrational_spectrum_raises_on_wrong_forces_length() -> None:
    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    with pytest.raises(SCGOValidationError, match="forces length"):
        constrained_vibrational_spectrum(
            atoms,
            np.eye(6, dtype=float),
            forces=np.zeros((5, 3), dtype=float),
            n_slab=0,
        )
