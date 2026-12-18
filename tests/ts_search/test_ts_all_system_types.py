"""End-to-end NEB first-order saddle discovery and vibrational characterization
tests across all six SCGO ``system_type`` regimes (CPU TorchSim + CUDA MACE).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms, FixBondLengths
from ase_ga.data import DataConnection

if TYPE_CHECKING:
    import torch

torch = pytest.importorskip("torch")
pytest.importorskip("torch_sim")
from torch_sim.models.interface import ModelInterface  # noqa: E402
from torch_sim.workflows.neb import _minimum_image  # noqa: E402

from scgo import (  # noqa: E402
    SurfaceSystemConfig,
    get_low_effort_torchsim_ga_params,
    get_low_effort_ts_search_params,
    make_defected_graphite_surface_config,
    make_n_doped_graphite_surface_config,
    run_go_ts,
)
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer  # noqa: E402
from scgo.metadata.atoms import set_tags  # noqa: E402
from scgo.surface.partition import prepare_slab_search_surface_config  # noqa: E402
from scgo.surface.pbc import normalize_slab_pbc  # noqa: E402
from scgo.system_types import AdsorbateDefinition, SystemType  # noqa: E402
from scgo.ts_search.neb_surface import constrained_vibrational_spectrum  # noqa: E402
from scgo.ts_search.transition_state import (  # noqa: E402
    idpp_band_optimization_priority,
)
from scgo.ts_search.transition_state_run import (  # noqa: E402
    run_transition_state_search,
)
from scgo.utils.path_keys import resolve_run_path_key  # noqa: E402
from tests.helpers import (  # noqa: E402
    assert_ts_result_valid,
    create_preparedb,
    mark_test_minima_as_final,
)


def _oh_fragment() -> Atoms:
    return Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])


class _InvariantGasDoubleWellModel(ModelInterface):
    """Translation/rotation-invariant interatomic PES with a single first-order saddle.

    - For 3-atom ``gas_cluster`` (``Pt3``): ``r01`` and ``r12`` sit in harmonic
      wells at ``2.50 Å`` while ``r02`` has a double well with minima near
      ``2.45`` and ``3.45 Å`` and an exact first-order saddle at ``2.95 Å``.
    - For 4-atom ``gas_cluster_adsorbate`` (``Pt2OH`` with ``FixBondLengths([[2, 3]])``):
      ``r01`` sits at ``2.50 Å``, ``0.5*(r02 + r12)`` at ``2.20 Å``, ``r02 - r12``
      has a double well at ``±0.60 Å`` (bridge saddle at ``0.0 Å``), and ``H`` is
      stabilized radially outward at ``d(O, H) = 0.97 Å``.
    """

    def __init__(self, *, dtype: Any = None) -> None:
        super().__init__()
        self._device = torch.device("cpu")
        self._dtype = torch.float64 if dtype is None else dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"

    @staticmethod
    def _single_energy(sp: torch.Tensor) -> torch.Tensor:
        n = sp.shape[0]
        if n == 3:
            r01 = torch.linalg.vector_norm(sp[1] - sp[0])
            r12 = torch.linalg.vector_norm(sp[2] - sp[1])
            r02 = torch.linalg.vector_norm(sp[2] - sp[0])
            u = (r02 - 2.95) / 0.50
            return (
                3.0 * (r01 - 2.50) ** 2
                + 3.0 * (r12 - 2.50) ** 2
                + 1.10 * (u**2 - 1.0) ** 2
                + 0.06 * u
            )
        if n == 4:
            r01 = torch.linalg.vector_norm(sp[1] - sp[0])
            r02 = torch.linalg.vector_norm(sp[2] - sp[0])
            r12 = torch.linalg.vector_norm(sp[2] - sp[1])
            r23 = torch.linalg.vector_norm(sp[3] - sp[2])
            r03 = torch.linalg.vector_norm(sp[3] - sp[0])
            r13 = torch.linalg.vector_norm(sp[3] - sp[1])
            cross_n = torch.cross(sp[1] - sp[0], sp[2] - sp[0], dim=0)
            oop = torch.dot(sp[3] - sp[2], cross_n)
            s_mid = 0.5 * (r02 + r12)
            q_asym = (r02 - r12) / 0.55
            return (
                4.0 * (r01 - 2.50) ** 2
                + 4.0 * (s_mid - 2.20) ** 2
                + 1.05 * (q_asym**2 - 1.0) ** 2
                + 0.15 * q_asym
                + 5.0 * (r23 - 0.97) ** 2
                + 2.5 * ((r03 - r02) - 0.68) ** 2
                + 2.5 * ((r13 - r12) - 0.68) ** 2
                + 1.5 * oop**2
            )
        raise AssertionError(f"Unexpected gas test atom count {n}")

    def forward(self, state: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        with torch.enable_grad():
            pos = state.positions.detach().to(self._dtype).clone().requires_grad_(True)
            counts = state.n_atoms_per_system.tolist()
            energies = torch.stack(
                [self._single_energy(sp) for sp in pos.split(counts)]
            )
            (grad,) = torch.autograd.grad(energies.sum(), pos)
        return {"energy": energies.detach(), "forces": (-grad).detach()}

    def get_hessian(self, atoms: Atoms) -> np.ndarray:
        x0 = torch.tensor(
            atoms.get_positions().ravel(), dtype=torch.float64, requires_grad=True
        )
        return (
            torch.autograd.functional.hessian(
                lambda fx: self._single_energy(fx.reshape(-1, 3)), x0
            )
            .detach()
            .numpy()
        )


class _PeriodicSlabDoubleWellModel(ModelInterface):
    """Strictly periodic slab PES with one double-well hopping atom and harmonic spectators."""

    def __init__(
        self,
        *,
        ref_positions: np.ndarray,
        hop_index: int,
        oh_pair: tuple[int, int] | None = None,
        half_span: float = 0.65,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self._device = torch.device("cpu")
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self._ref = torch.tensor(ref_positions, dtype=dtype)
        self._hop_idx = int(hop_index)
        self._oh_pair = oh_pair
        self._half_span = float(half_span)

    def _single_energy(
        self, sp: torch.Tensor, cell_i: torch.Tensor, pbc_i: torch.Tensor
    ) -> torch.Tensor:
        anchor_shift = _minimum_image(
            (sp[0] - self._ref[0]).unsqueeze(0), cell_i, pbc_i
        )[0]
        disp = _minimum_image(sp - self._ref - anchor_shift, cell_i, pbc_i)
        excluded = {self._hop_idx}
        if self._oh_pair is not None:
            excluded.add(self._oh_pair[1])
        keep_idx = [i for i in range(sp.shape[0]) if i not in excluded]
        e_sys = (
            3.5 * (disp[keep_idx] ** 2).sum()
            if keep_idx
            else torch.tensor(0.0, dtype=sp.dtype)
        )
        dx_hop = disp[self._hop_idx, 0] / self._half_span
        dyz_hop = disp[self._hop_idx, 1:]
        e_sys = (
            e_sys
            + 1.15 * (dx_hop**2 - 1.0) ** 2
            + 0.15 * dx_hop
            + 3.5 * (dyz_hop**2).sum()
        )
        if self._oh_pair is not None:
            o_i, h_i = self._oh_pair
            dr_oh = _minimum_image((sp[h_i] - sp[o_i]).unsqueeze(0), cell_i, pbc_i)[0]
            target_oh = torch.tensor([0.0, 0.0, 0.97], dtype=sp.dtype)
            e_sys = e_sys + 4.0 * ((dr_oh - target_oh) ** 2).sum()
        return e_sys

    def forward(self, state: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        with torch.enable_grad():
            pos = state.positions.detach().to(self._dtype).clone().requires_grad_(True)
            counts = state.n_atoms_per_system.tolist()
            energies = torch.stack(
                [
                    self._single_energy(
                        sp, state.cell[sys_i].to(self._dtype), state.pbc[sys_i]
                    )
                    for sys_i, sp in enumerate(pos.split(counts))
                ]
            )
            (grad,) = torch.autograd.grad(energies.sum(), pos)
        return {"energy": energies.detach(), "forces": (-grad).detach()}

    def get_hessian(self, atoms: Atoms) -> np.ndarray:
        cell_i = torch.tensor(np.asarray(atoms.cell.array), dtype=torch.float64)
        pbc_i = torch.as_tensor(atoms.pbc, dtype=torch.bool)
        x0 = torch.tensor(
            atoms.get_positions().ravel(), dtype=torch.float64, requires_grad=True
        )
        return (
            torch.autograd.functional.hessian(
                lambda fx: self._single_energy(fx.reshape(-1, 3), cell_i, pbc_i), x0
            )
            .detach()
            .numpy()
        )


def test_two_tier_idpp_priority_ranks_clear_then_descending_shallow_then_endpoint() -> (
    None
):
    """Two-tier interior IDPP priority ranks clear saddles (asc) > shallow (desc) > endpoint."""
    clear_simple = idpp_band_optimization_priority(
        [0.0, 0.3, 0.65, 0.2], min_saddle_prominence=0.05
    )  # prom = 0.45 >= 0.35
    clear_tall = idpp_band_optimization_priority(
        [0.0, 0.9, 2.00, 0.2], min_saddle_prominence=0.05
    )  # prom = 1.80 >= 0.35
    shallow_strong = idpp_band_optimization_priority(
        [0.0, 0.2, 0.42, 0.2], min_saddle_prominence=0.05
    )  # prom = 0.22 in [0.05, 0.35)
    shallow_weak = idpp_band_optimization_priority(
        [0.0, 0.2, 0.26, 0.2], min_saddle_prominence=0.05
    )  # prom = 0.06 in [0.05, 0.35)
    endpoint_max = idpp_band_optimization_priority(
        [0.0, 0.1, 0.2, 0.3], min_saddle_prominence=0.05
    )
    sub_threshold = idpp_band_optimization_priority(
        [0.0, 0.15, 0.22, 0.2], min_saddle_prominence=0.05
    )  # prom = 0.02 < 0.05

    ordered = sorted(
        [
            sub_threshold,
            endpoint_max,
            shallow_weak,
            clear_tall,
            shallow_strong,
            clear_simple,
        ],
        key=lambda item: (-item[0], item[1], item[2]),
    )
    assert ordered == [
        clear_simple,
        clear_tall,
        shallow_strong,
        shallow_weak,
        endpoint_max,
        sub_threshold,
    ]


def test_periodic_neb_unwrap_eliminates_boundary_jump() -> None:
    """Wrapped product slab coordinates across a periodic boundary unwrap before NEB forces."""
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab)
    n_slab = len(slab)
    top_z = float(slab.positions[:, 2].max())
    ref = slab.copy() + Atoms("Pt", positions=[[2.0, 2.0, top_z + 2.0]])
    ref.set_constraint(FixAtoms(indices=list(range(n_slab - 2))))

    model = _PeriodicSlabDoubleWellModel(
        ref_positions=ref.get_positions(),
        hop_index=n_slab,
        half_span=0.60,
    )
    relaxer = TorchSimBatchRelaxer(model=model, device="cpu", dtype=torch.float64)

    band: list[Atoms] = []
    xs = np.linspace(-0.60, 0.60, 5)
    for k, x_off in enumerate(xs):
        img = ref.copy()
        p = img.get_positions()
        p[n_slab, 0] += float(x_off)
        # Simulate ASE NEB.interpolate(..., mic=True) leaving images[-1] wrapped by +L_x
        if k == len(xs) - 1:
            p[n_slab - 1, 0] += float(img.cell[0, 0])
            p[n_slab, 0] -= float(img.cell[0, 0])
        img.set_positions(p, apply_constraint=False)
        band.append(img)

    [out] = relaxer.relax_neb_bands(
        [band],
        fmax=1e-3,
        max_steps=150,
        spring_constant=0.5,
        climb=True,
        two_stage=True,
    )
    assert out.converged is True
    assert not out.failed
    max_idx = int(np.argmax(out.energies))
    assert max_idx == 2
    assert out.energies[max_idx] - min(
        out.energies[0], out.energies[-1]
    ) == pytest.approx(1.30, abs=0.06)


def test_constrained_vibrational_spectrum_eckart_and_riemannian_fixbondlengths() -> (
    None
):
    """Constrained spectrum projects 6 Eckart + 1 FixBondLengths mode with Riemannian curvature."""
    atoms = Atoms(
        "Pt2OH",
        positions=[
            [-1.25, 0.0, 0.0],
            [1.25, 0.0, 0.0],
            [0.0, 1.81, 0.0],
            [0.0, 2.86, 0.0],  # stretched OH = 1.05 A so bond Lagrange multiplier != 0
        ],
    )
    atoms.set_constraint(FixBondLengths([[2, 3]]))
    model = _InvariantGasDoubleWellModel(dtype=torch.float64)

    def _energy_from_flat(flat_x: torch.Tensor) -> torch.Tensor:
        return model._single_energy(flat_x.reshape(-1, 3))

    flat0 = torch.tensor(
        atoms.get_positions().ravel(), dtype=torch.float64, requires_grad=True
    )
    hess_np = model.get_hessian(atoms)
    grad_t = torch.autograd.grad(_energy_from_flat(flat0), flat0)[0]
    forces_np = (-grad_t).detach().numpy().reshape(-1, 3)

    spec = constrained_vibrational_spectrum(atoms, hess_np, forces=forces_np, n_slab=0)
    # 12 Cartesian DOFs - 6 Eckart - 1 FixBondLengths = 5 internal vibrational modes
    assert spec["freqs_cm"].size == 5
    assert spec["n_imaginary_modes"] == 1
    assert (
        spec["ts_imaginary_freq_cm"] is not None
        and spec["ts_imaginary_freq_cm"] < -15.0
    )

    # Geodesic curvature check along symmetric O-H rotation preserving ||r_H - r_O|| = d0:
    p_base = atoms.get_positions()
    d0 = float(np.linalg.norm(p_base[3] - p_base[2]))
    mid = 0.5 * (p_base[2] + p_base[3])
    e0 = float(
        _energy_from_flat(torch.tensor(p_base.ravel(), dtype=torch.float64)).detach()
    )
    eps = 1e-3
    e_pm = []
    for sign in (+1.0, -1.0):
        p_rot = p_base.copy()
        half_vec = 0.5 * np.array(
            [d0 * np.sin(sign * eps), d0 * np.cos(sign * eps), 0.0]
        )
        p_rot[2] = mid - half_vec
        p_rot[3] = mid + half_vec
        e_pm.append(
            float(
                _energy_from_flat(
                    torch.tensor(p_rot.ravel(), dtype=torch.float64)
                ).detach()
            )
        )
    d2e_geodesic = (e_pm[0] - 2.0 * e0 + e_pm[1]) / ((d0 * eps) ** 2)

    u_oh = (p_base[3] - p_base[2]) / d0
    g_oh = np.zeros(12)
    g_oh[6:9] = -u_oh
    g_oh[9:12] = +u_oh
    lam_oh = -float(np.dot(forces_np.ravel(), g_oh) / np.dot(g_oh, g_oh))
    v = np.zeros(12)
    v[6] = -0.5
    v[9] = +0.5
    d2e_riemannian = float(v @ hess_np @ v - lam_oh / d0)
    assert d2e_riemannian == pytest.approx(d2e_geodesic, abs=1e-3)


def _write_minima_db(
    root: Path,
    path_key: str,
    structures: list[tuple[float, Atoms]],
) -> Path:
    searches_dir = root / f"{path_key}_searches"
    run_dir = searches_dir / "run_20260101_000000"
    run_dir.mkdir(parents=True, exist_ok=True)
    db_path = run_dir / "ga_go.db"
    db = create_preparedb(structures[0][1], db_path, population_size=10)
    for confid, (_e, atoms) in enumerate(structures, start=1):
        cand = atoms.copy()
        set_tags(cand, raw_score=0.0)
        cand.info["confid"] = confid
        db.add_unrelaxed_candidate(cand, description=f"min_{confid}")
    da = DataConnection(str(db_path))
    idx = 0
    while da.get_number_of_unrelaxed_candidates() > 0:
        cand = da.get_an_unrelaxed_candidate()
        energy, src = structures[idx]
        idx += 1
        cand.set_positions(src.get_positions(), apply_constraint=False)
        cand.set_constraint(list(src.constraints))
        set_tags(cand, potential_energy=float(energy), raw_score=-float(energy))
        da.add_relaxed_step(cand)
    mark_test_minima_as_final(db_path)
    return searches_dir


def _build_cpu_six_type_fixture(
    system_type: SystemType,
) -> dict[str, Any]:
    if system_type == "gas_cluster":
        model: ModelInterface = _InvariantGasDoubleWellModel()
        relaxer = TorchSimBatchRelaxer(
            model=model,
            device="cpu",
            dtype=torch.float64,
            force_tol=1e-4,
            max_steps=200,
        )
        a_seed = Atoms(
            "Pt3",
            positions=[[0.0, 0.0, 0.0], [1.25, 2.18, 0.0], [2.45, 0.0, 0.0]],
        )
        b_seed = Atoms(
            "Pt3",
            positions=[[0.0, 0.0, 0.0], [1.72, 1.81, 0.0], [3.45, 0.0, 0.0]],
        )
        [(ea, a_rel), (eb, b_rel)] = relaxer.relax_batch([a_seed, b_seed], steps=200)
        return {
            "composition": ["Pt", "Pt", "Pt"],
            "surface_config": None,
            "adsorbate_definition": None,
            "model": model,
            "minima": [(ea, a_rel), (eb, b_rel)],
        }

    if system_type == "gas_cluster_adsorbate":
        model = _InvariantGasDoubleWellModel()
        relaxer = TorchSimBatchRelaxer(
            model=model,
            device="cpu",
            dtype=torch.float64,
            force_tol=1e-4,
            max_steps=250,
        )
        a_seed = Atoms(
            "PtPdOH",
            positions=[
                [-1.25, 0.0, 0.0],
                [1.25, 0.0, 0.0],
                [-0.50, 1.75, 0.0],
                [-0.75, 2.69, 0.0],
            ],
        )
        b_seed = Atoms(
            "PtPdOH",
            positions=[
                [-1.25, 0.0, 0.0],
                [1.25, 0.0, 0.0],
                [0.50, 1.75, 0.0],
                [0.75, 2.69, 0.0],
            ],
        )
        for st_atoms in (a_seed, b_seed):
            st_atoms.set_constraint(FixBondLengths([[2, 3]]))
            st_atoms.set_tags([0, 0, 1, 1])
        [(ea, a_rel), (eb, b_rel)] = relaxer.relax_batch([a_seed, b_seed], steps=250)
        return {
            "composition": ["Pt", "Pd", "O", "H"],
            "surface_config": None,
            "adsorbate_definition": AdsorbateDefinition(
                core_symbols=["Pt", "Pd"],
                adsorbate_symbols=["O", "H"],
                adsorbate_fragment_lengths=[2],
            ),
            "model": model,
            "minima": [(ea, a_rel), (eb, b_rel)],
        }

    slab = fcc111("Pt", size=(3, 4, 2), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab)
    if system_type == "surface":
        # Create a top-layer vacancy so the adjacent top-layer Pt atom hops across +/-0.60 A
        del slab[-1]
        surf_cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt_vac",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.8,
        )
        prep_cfg, part = prepare_slab_search_surface_config(surf_cfg)
        base = prep_cfg.slab.copy()
        base.set_constraint(FixAtoms(indices=list(range(part.n_fixed))))
        hop_idx = len(base) - 1
        oh_pair = None
        comp: list[str] = []
        ads_def = None
    elif system_type == "surface_adsorbate":
        surf_cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt_ads",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.8,
        )
        prep_cfg, part = prepare_slab_search_surface_config(surf_cfg)
        top_z = float(prep_cfg.slab.positions[:, 2].max())
        oh = Atoms("OH", positions=[[3.5, 3.5, top_z + 1.9], [3.5, 3.5, top_z + 2.87]])
        base = prep_cfg.slab.copy() + oh
        n_s = len(prep_cfg.slab)
        tags = [0] * n_s + [1, 1]
        base.set_tags(tags)
        base.set_constraint(
            [
                FixAtoms(indices=list(range(part.n_fixed))),
                FixBondLengths([[n_s, n_s + 1]]),
            ]
        )
        hop_idx = n_s
        oh_pair = (n_s, n_s + 1)
        comp = ["O", "H"]
        ads_def = AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        )
    elif system_type == "surface_cluster":
        surf_cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt_clust",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.8,
        )
        n_s = len(slab)
        top_z = float(slab.positions[:, 2].max())
        # Fix bottom layer (first 12 atoms of 3x4x2 slab)
        clust = Atoms(
            "Pt2", positions=[[1.8, 2.4, top_z + 2.0], [4.8, 2.4, top_z + 2.0]]
        )
        base = slab.copy() + clust
        base.set_constraint(FixAtoms(indices=list(range(12))))
        hop_idx = n_s + 1
        oh_pair = None
        comp = ["Pt", "Pt"]
        ads_def = None
    else:
        assert system_type == "surface_cluster_adsorbate"
        surf_cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt_clust_ads",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.8,
        )
        n_s = len(slab)
        top_z = float(slab.positions[:, 2].max())
        mob = Atoms(
            "Pt2OH",
            positions=[
                [2.2, 2.4, top_z + 2.0],
                [4.7, 2.4, top_z + 2.0],
                [3.45, 2.4, top_z + 3.4],
                [3.45, 2.4, top_z + 4.37],
            ],
        )
        base = slab.copy() + mob
        base.set_tags([0] * n_s + [0, 0, 1, 1])
        base.set_constraint(
            [FixAtoms(indices=list(range(12))), FixBondLengths([[n_s + 2, n_s + 3]])]
        )
        hop_idx = n_s + 2
        oh_pair = (n_s + 2, n_s + 3)
        comp = ["Pt", "Pt", "O", "H"]
        ads_def = AdsorbateDefinition(
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        )

    model = _PeriodicSlabDoubleWellModel(
        ref_positions=base.get_positions(),
        hop_index=hop_idx,
        oh_pair=oh_pair,
        half_span=0.55,
    )
    relaxer = TorchSimBatchRelaxer(
        model=model, device="cpu", dtype=torch.float64, force_tol=1e-4, max_steps=200
    )
    a_seed = base.copy()
    b_seed = base.copy()
    pa = a_seed.get_positions()
    pb = b_seed.get_positions()
    pa[hop_idx, 0] -= 0.55
    pb[hop_idx, 0] += 0.55
    if oh_pair is not None:
        pa[oh_pair[1], 0] -= 0.55
        pb[oh_pair[1], 0] += 0.55
    # Wrap one top-layer slab atom across the periodic boundary in product to exercise MIC chain-unwrapping!
    pb[13, 0] += float(base.cell[0, 0])
    a_seed.set_positions(pa, apply_constraint=False)
    b_seed.set_positions(pb, apply_constraint=False)
    [(ea, a_rel), (eb, b_rel)] = relaxer.relax_batch([a_seed, b_seed], steps=200)
    return {
        "composition": comp,
        "surface_config": surf_cfg,
        "adsorbate_definition": ads_def,
        "model": model,
        "minima": [(ea, a_rel), (eb, b_rel)],
    }


@pytest.mark.parametrize(
    "system_type",
    [
        "gas_cluster",
        "gas_cluster_adsorbate",
        "surface_cluster",
        "surface_cluster_adsorbate",
        "surface",
        "surface_adsorbate",
    ],
)
def test_neb_finds_first_order_ts_across_all_six_system_types_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system_type: SystemType,
) -> None:
    """``run_transition_state_search`` locates an ``N_imag == 1`` saddle for all 6 system types."""
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_calculator_class", lambda _name: object
    )
    spec = _build_cpu_six_type_fixture(system_type)
    path_key = resolve_run_path_key(
        spec["composition"],
        system_type=system_type,
        surface_config=spec["surface_config"],
        adsorbate_definition=spec["adsorbate_definition"],
    )
    searches_dir = _write_minima_db(tmp_path, path_key, spec["minima"])
    model = spec["model"]

    results = run_transition_state_search(
        spec["composition"],
        system_type=system_type,
        output_dir=tmp_path,
        searches_dir=searches_dir,
        params={"calculator": "MACE"},
        seed=42,
        verbosity=0,
        max_pairs=2,
        neb_fmax=0.01,
        neb_steps=300,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={
            "model": model,
            "device": "cpu",
            "dtype": torch.float64,
        },
        surface_config=spec["surface_config"],
        adsorbate_definition=spec["adsorbate_definition"],
        connectivity_factor=1.8,
    )

    assert len(results) >= 1, f"No TS results returned for {system_type}"
    succeeded = [r for r in results if r.get("status") == "success"]
    assert succeeded, f"Expected successful TS for {system_type}, got {results}"
    ts_res = succeeded[0]
    assert_ts_result_valid(
        ts_res,
        barrier_range=(0.5, 2.0),
        require_interior_ts=True,
    )
    assert ts_res["n_imaginary_modes"] == 1, (
        f"{system_type}: expected exact first-order saddle (n_imaginary_modes=1), "
        f"got {ts_res['n_imaginary_modes']} (freq={ts_res.get('ts_imaginary_freq_cm')})"
    )
    assert ts_res["ts_imaginary_freq_cm"] is not None
    assert float(ts_res["ts_imaginary_freq_cm"]) < -15.0
    assert ts_res["ts_mode_tangent_overlap"] is not None
    assert float(ts_res["ts_mode_tangent_overlap"]) > 0.85


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_get_hessian_matches_finite_difference_and_geodesic_curvature_gpu() -> (
    None
):
    """``MACE.get_hessian`` (backprop + r²SCAN-D3) matches central FD and Riemannian geodesic."""
    from scgo.calculators.mace_helpers import MACE
    from tests.integration.gpu_smoke_common import (
        assert_analytical_hessian_matches_fd_and_geodesic,
    )

    calc = MACE(device="cuda", default_dtype="float64")
    assert_analytical_hessian_matches_fd_and_geodesic(
        calc,
        fd_delta=1e-4,
        h_atol=1e-3,
        geod_atol=1e-3,
        geod_eps=1e-3,
    )


def _gpu_mace_case_spec(system_type: SystemType) -> dict[str, Any]:
    if system_type == "gas_cluster":
        return {
            "composition": ["Pt"] * 5,
            "surface_config": None,
            "adsorbates": None,
            "freeze_ads": False,
            "connectivity": 1.35,
            "max_pairs": 3,
            "neb_fmax": 0.05,
        }
    if system_type == "gas_cluster_adsorbate":
        return {
            "composition": ["Pt"] * 4,
            "surface_config": None,
            "adsorbates": [_oh_fragment()],
            "freeze_ads": True,
            "connectivity": 1.5,
            "max_pairs": 3,
            "neb_fmax": 0.05,
        }
    if system_type == "surface_cluster":
        slab = fcc111("Pt", size=(3, 4, 2), vacuum=7.0, orthogonal=True)
        normalize_slab_pbc(slab)
        cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt111_3x4x2",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.35,
        )
        return {
            "composition": ["Pt"] * 4,
            "surface_config": cfg,
            "adsorbates": None,
            "freeze_ads": False,
            "connectivity": 1.5,
            "max_pairs": 3,
            "neb_fmax": 0.05,
        }
    if system_type == "surface_cluster_adsorbate":
        slab = fcc111("Pt", size=(3, 3, 2), vacuum=7.0, orthogonal=False)
        normalize_slab_pbc(slab)
        cfg = SurfaceSystemConfig(
            slab=slab,
            name="pt111_3x3x2",
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
            structure_connectivity_factor=1.35,
        )
        return {
            "composition": ["Pt"] * 3,
            "surface_config": cfg,
            "adsorbates": [_oh_fragment()],
            "freeze_ads": True,
            "connectivity": 1.5,
            "max_pairs": 3,
            "neb_fmax": 0.05,
            "ga_pop": 24,
            "ga_niter": 4,
        }
    if system_type == "surface":
        cfg = make_defected_graphite_surface_config(
            slab_layers=2,
            slab_repeat_xy=3,
            vacuum=14.0,
            n_vacancies=2,
            seed=42,
            structure_connectivity_factor=1.8,
        )
        return {
            "composition": [],
            "surface_config": cfg,
            "adsorbates": None,
            "freeze_ads": False,
            "connectivity": 1.8,
            "max_pairs": 2,
            "neb_fmax": 0.05,
            "ga_pop": 20,
            "ga_niter": 4,
        }
    assert system_type == "surface_adsorbate"
    cfg = make_n_doped_graphite_surface_config(
        slab_layers=2,
        slab_repeat_xy=3,
        vacuum=14.0,
        n_dopants=2,
        seed=42,
        structure_connectivity_factor=1.8,
    )
    return {
        "composition": [],
        "surface_config": cfg,
        "adsorbates": [_oh_fragment()],
        "freeze_ads": True,
        "connectivity": 1.8,
        "max_pairs": 3,
        # Soft azimuthal OH torsion on flat N-doped graphite requires 0.02 eV/A
        # to relax out the second negative mode into an exact N_imag == 1 saddle.
        "neb_fmax": 0.02,
        "ga_pop": 20,
        "ga_niter": 4,
    }


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
@pytest.mark.slow
@pytest.mark.parametrize(
    "system_type",
    [
        "gas_cluster",
        "gas_cluster_adsorbate",
        "surface_cluster",
        "surface_cluster_adsorbate",
        "surface",
        "surface_adsorbate",
    ],
)
def test_run_go_ts_finds_real_first_order_mace_ts_across_all_six_system_types_gpu(
    tmp_path: Path,
    system_type: SystemType,
) -> None:
    """End-to-end GPU MACE ``run_go_ts`` finds a vibrationally verified ``N_imag == 1`` TS for all 6 types."""
    spec = _gpu_mace_case_spec(system_type)
    out_dir = tmp_path / f"mace_all6_{system_type}"

    go_params = get_low_effort_torchsim_ga_params(
        system_type=system_type,
        surface_config=spec["surface_config"],
        seed=42,
    )
    go_params["connectivity_factor"] = spec["connectivity"]
    if spec["freeze_ads"]:
        go_params["freeze_adsorbate_internal_geometry"] = True
    go_params["optimizer_params"]["ga"]["previous_search_glob"] = str(
        out_dir / "**" / "*.db"
    )
    if "ga_pop" in spec:
        go_params["optimizer_params"]["ga"]["population_size"] = spec["ga_pop"]
    if "ga_niter" in spec:
        go_params["optimizer_params"]["ga"]["niter"] = spec["ga_niter"]

    ts_params = get_low_effort_ts_search_params(
        "MACE",
        None,
        system_type=system_type,
        surface_config=spec["surface_config"],
        seed=42,
    )
    ts_params["max_pairs"] = spec["max_pairs"]
    ts_params["connectivity_factor"] = spec["connectivity"]
    ts_params["neb_fmax"] = spec["neb_fmax"]
    ts_params["torchsim_fmax"] = spec["neb_fmax"]

    summary = run_go_ts(
        spec["composition"],
        go_params=go_params,
        ts_params=ts_params,
        seed=42,
        verbosity=0,
        output_dir=out_dir,
        system_type=system_type,
        surface_config=spec["surface_config"],
        adsorbates=spec["adsorbates"],
        log_summary=False,
    )

    assert summary["ts_success_count"] >= 1, (
        f"{system_type}: expected >= 1 converged interior TS, got "
        f"{summary['ts_success_count']}/{summary['ts_total_count']}: {summary['ts_results']}"
    )
    succeeded = [r for r in summary["ts_results"] if r.get("status") == "success"]
    assert succeeded
    for res in succeeded:
        assert_ts_result_valid(
            res,
            barrier_range=(0.02, 8.0),
            require_interior_ts=True,
        )

    first_order = [
        r
        for r in succeeded
        if r.get("n_imaginary_modes") == 1
        and (r.get("ts_mode_tangent_overlap") or 0.0) >= 0.55
    ]
    assert first_order, (
        f"{system_type}: no converged TS verified as a first-order saddle (n_imaginary_modes==1): "
        f"{[(r.get('pair_id'), r.get('n_imaginary_modes'), r.get('ts_imaginary_freq_cm'), r.get('ts_mode_tangent_overlap')) for r in succeeded]}"
    )


def test_targeted_and_rigid_core_cluster_adsorbate_ts_and_go_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU verification of targeted hop vs restructuring TS selection/gating and rigid-core GO/NEB."""
    from ase.calculators.emt import EMT

    from scgo import run_ts_search
    from scgo.algorithms.basinhopping_go import bh_go
    from scgo.algorithms.geneticalgorithm_go_torchsim import ga_go

    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_calculator_class", lambda _name: object
    )

    spec = _build_cpu_six_type_fixture("surface_cluster_adsorbate")
    surf_cfg = spec["surface_config"]
    ads_def = spec["adsorbate_definition"]
    comp = spec["composition"]
    n_s = len(surf_cfg.slab)
    (_, min_a), (_, min_b) = spec["minima"]

    # Add a 3rd minimum on the same slab with a genuinely restructured Pt2 core (+0.75 A shift on core atom 1)
    min_c_seed = min_a.copy()
    pc = min_c_seed.get_positions()
    pc[n_s + 1, 0] += 0.80
    pc[n_s + 1, 1] += 0.45
    min_c_seed.set_positions(pc, apply_constraint=False)
    restruct_model = _PeriodicSlabDoubleWellModel(
        ref_positions=0.5 * (min_a.get_positions() + min_c_seed.get_positions()),
        hop_index=n_s + 1,
        oh_pair=(n_s + 2, n_s + 3),
        half_span=0.40,
    )
    restruct_relaxer = TorchSimBatchRelaxer(
        model=restruct_model,
        device="cpu",
        dtype=torch.float64,
        force_tol=1e-4,
        max_steps=200,
    )
    [(ec_a, rel_ca), (ec_c, rel_cc)] = restruct_relaxer.relax_batch(
        [min_a.copy(), min_c_seed], steps=200
    )

    path_key = resolve_run_path_key(
        comp,
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
    )

    # 1. Rigid-core TS search on slightly perturbed flexible-core minima exercises core FixAtoms + polish.
    pert_b = min_b.copy()
    pb_pert = pert_b.get_positions()
    pb_pert[n_s, 1] += 0.03
    pert_b.set_positions(pb_pert, apply_constraint=False)
    rigid_dir = tmp_path / "rigid_cpu"
    rigid_searches = _write_minima_db(
        rigid_dir,
        path_key,
        [(spec["minima"][0][0], min_a), (spec["minima"][1][0], pert_b)],
    )
    rigid_res = run_transition_state_search(
        comp,
        system_type="surface_cluster_adsorbate",
        output_dir=rigid_dir,
        searches_dir=rigid_searches,
        params={"calculator": "MACE"},
        seed=7,
        verbosity=0,
        max_pairs=1,
        neb_fmax=0.01,
        neb_steps=250,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={
            "model": spec["model"],
            "device": "cpu",
            "dtype": torch.float64,
        },
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
        connectivity_factor=1.8,
        freeze_core_geometry=True,
    )
    assert len(rigid_res) == 1 and rigid_res[0]["status"] == "success"
    r0 = rigid_res[0]
    assert r0["n_imaginary_modes"] == 1
    assert r0["ts_mechanism"] == "adsorbate_repositioning"
    assert float(r0["endpoint_core_rms"]) < 1e-6
    assert float(r0["ts_core_rms"]) < 1e-6
    assert float(r0["ts_mode_core_weight"]) == pytest.approx(0.0, abs=1e-8)
    assert float(r0["ts_mode_adsorbate_weight"]) == pytest.approx(1.0, abs=1e-8)

    # 2. Nanoparticle-restructuring TS search on mixed pool [rel_ca (core A, OH left), min_b_on_ca (core A, OH right), rel_cc (core C)].
    same_core_hop = rel_ca.copy()
    p_hop = same_core_hop.get_positions()
    p_hop[n_s + 2 :, 0] += 0.95
    same_core_hop.set_positions(p_hop, apply_constraint=False)
    mix_dir = tmp_path / "restruct_cpu"
    mix_searches = _write_minima_db(
        mix_dir,
        path_key,
        [(ec_a, rel_ca), (ec_a + 0.08, same_core_hop), (ec_c, rel_cc)],
    )
    restruct_res = run_transition_state_search(
        comp,
        system_type="surface_cluster_adsorbate",
        output_dir=mix_dir,
        searches_dir=mix_searches,
        params={"calculator": "MACE"},
        seed=11,
        verbosity=0,
        max_pairs=2,
        neb_fmax=0.01,
        neb_steps=250,
        use_torchsim=True,
        use_parallel_neb=True,
        torchsim_params={
            "model": restruct_model,
            "device": "cpu",
            "dtype": torch.float64,
        },
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
        connectivity_factor=1.8,
        ts_target_mode="nanoparticle_restructuring",
    )
    succ_restruct = [r for r in restruct_res if r.get("status") == "success"]
    assert succ_restruct, f"Expected restructuring TS, got {restruct_res}"
    rr = succ_restruct[0]
    assert rr["n_imaginary_modes"] == 1
    assert rr["ts_mechanism"] == "nanoparticle_restructuring"
    assert float(rr["endpoint_core_rms"]) >= 0.50
    assert float(rr["ts_mode_core_weight"]) >= 0.50

    # 3. Rigid-core GO (GA + BH) on gas_cluster_adsorbate preserves exact reference_core coordinates.
    ref_core = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.55, 0.0, 0.0], [1.27, 2.21, 0.0]],
    )
    gas_ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    ga_structs = ga_go(
        ["Pt", "Pt", "Pt", "O", "H"],
        str(tmp_path / "ga_rigid"),
        np.random.default_rng(5),
        EMT(),
        population_size=4,
        niter=1,
        niter_local_relaxation=15,
        fmax=0.2,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=gas_ads_def,
        adsorbate_fragment_template=[_oh_fragment()],
        freeze_adsorbate_internal_geometry=True,
        freeze_core_geometry=True,
        reference_core=ref_core,
        connectivity_factor=1.6,
    )
    assert ga_structs
    for _e, st in ga_structs:
        np.testing.assert_allclose(
            st.get_positions()[:3], ref_core.get_positions(), atol=1e-7
        )

    seed_bh = ga_structs[0][1].copy()
    seed_bh.calc = EMT()
    bh_structs = bh_go(
        seed_bh,
        str(tmp_path / "bh_rigid"),
        niter=2,
        niter_local_relaxation=10,
        fmax=0.2,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=gas_ads_def,
        adsorbate_fragment_template=[_oh_fragment()],
        freeze_adsorbate_internal_geometry=True,
        freeze_core_geometry=True,
        reference_core=ref_core,
        connectivity_factor=1.6,
        rng=np.random.default_rng(5),
    )
    assert bh_structs
    for _e, st in bh_structs:
        np.testing.assert_allclose(
            st.get_positions()[:3], ref_core.get_positions(), atol=1e-7
        )
    _ = run_ts_search


def _pt4_oh_pt111_surface_config() -> SurfaceSystemConfig:
    slab = fcc111("Pt", size=(3, 3, 2), vacuum=7.0, orthogonal=False)
    normalize_slab_pbc(slab)
    return SurfaceSystemConfig(
        slab=slab,
        name="pt111_3x3x2",
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        comparator_use_mic=True,
        structure_connectivity_factor=1.35,
    )


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
@pytest.mark.slow
def test_supported_nanoparticle_adsorbate_ts_targeting_selectivity_gpu(
    tmp_path: Path,
) -> None:
    """Shared Pt4+OH/Pt(111) MACE pool yields adsorbate-hop TS vs Pt4-restructuring TS on demand."""
    from scgo import run_ts_search
    from scgo.calculators.torchsim_params import build_torchsim_params
    from scgo.cluster_adsorbate.constraints import prepare_atoms_for_local_relax

    surf_cfg = _pt4_oh_pt111_surface_config()
    slab = surf_cfg.slab.copy()
    n_s = len(slab)
    top_z = float(slab.positions[:, 2].max())

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"] * 4,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    # Shared base Pt3 triangle on fcc hollows of 3x3 Pt(111) + 4th Pt atom in two elementary sites:
    # (1) 2D planar Pt4 diamond ([9.60, 5.55]) with OH on Pt[0] vs Pt[2] (adsorbate hop), and
    # (2) 3D 2nd-layer-bridge Pt4 ([7.60, 4.35, top_z+4.05]) with spectator OH on Pt[0] (Pt4 restructuring).
    b0 = [5.48, 3.17, top_z + 2.22]
    b1 = [8.28, 3.19, top_z + 2.22]
    b2 = [6.89, 5.50, top_z + 2.22]
    oh_pt0 = np.array([[4.85, 2.90, top_z + 4.20], [4.15, 2.55, top_z + 4.80]])
    oh_pt2 = np.array([[6.89, 5.75, top_z + 4.10], [6.89, 6.45, top_z + 4.75]])

    seeds: list[Atoms] = []
    for p3, oh_pos in (
        ([9.60, 5.55, top_z + 2.22], oh_pt0),
        ([9.60, 5.55, top_z + 2.22], oh_pt2),
        ([7.60, 4.35, top_z + 4.05], oh_pt0),
    ):
        cand = slab.copy() + Atoms(
            "Pt4OH", positions=np.vstack([[b0, b1, b2, p3], oh_pos])
        )
        cand.set_tags([0] * n_s + [0, 0, 0, 0, 1, 1])
        seeds.append(
            prepare_atoms_for_local_relax(
                cand,
                surface_mode=True,
                surface_config=surf_cfg,
                n_slab=n_s,
                freeze_adsorbate_internal_geometry=True,
                adsorbate_definition=ads_def,
                adsorbate_fragment_templates=[_oh_fragment()],
            )
        )

    relaxer = TorchSimBatchRelaxer(
        **build_torchsim_params(
            "MACE", {"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}
        ),
        device="cuda",
        dtype=torch.float64,
        force_tol=0.02,
        max_steps=350,
    )
    relaxed = relaxer.relax_batch(seeds, steps=350)
    del relaxer

    path_key = resolve_run_path_key(
        ["Pt", "Pt", "Pt", "Pt", "O", "H"],
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
    )
    searches_dir = _write_minima_db(tmp_path, path_key, relaxed)

    def _run_mode(target_mode: str) -> list[dict[str, Any]]:
        mode_out = tmp_path / f"out_{target_mode}"
        ts_params = get_low_effort_ts_search_params(
            "MACE",
            None,
            system_type="surface_cluster_adsorbate",
            surface_config=surf_cfg,
            seed=42,
        )
        ts_params["ts_target_mode"] = target_mode
        ts_params["energy_gap_threshold"] = 2.0
        ts_params["max_pairs"] = 2
        ts_params["connectivity_factor"] = 1.55
        ts_params["neb_fmax"] = 0.05
        ts_params["torchsim_fmax"] = 0.05
        return run_ts_search(
            ["Pt"] * 4,
            ts_params=ts_params,
            seed=42,
            verbosity=0,
            output_dir=mode_out,
            searches_dir=searches_dir,
            system_type="surface_cluster_adsorbate",
            surface_config=surf_cfg,
            adsorbates=[_oh_fragment()],
            log_summary=False,
        )

    hop_results = _run_mode("adsorbate_repositioning")
    hop_succ = [r for r in hop_results if r.get("status") == "success"]
    assert hop_succ, f"Expected adsorbate_repositioning TS, got {hop_results}"
    hop_first = [r for r in hop_succ if r.get("n_imaginary_modes") == 1]
    assert hop_first, f"Expected N_imag==1 adsorbate hop TS, got {hop_succ}"
    h_ts = hop_first[0]
    assert h_ts["ts_mechanism"] == "adsorbate_repositioning"
    assert float(h_ts["endpoint_core_rms"]) <= 0.55
    assert float(h_ts["endpoint_ads_hop"]) >= 0.65
    assert float(h_ts["ts_mode_adsorbate_weight"]) >= 0.90

    rest_results = _run_mode("nanoparticle_restructuring")
    rest_succ = [r for r in rest_results if r.get("status") == "success"]
    assert rest_succ, f"Expected nanoparticle_restructuring TS, got {rest_results}"
    rest_first = [r for r in rest_succ if r.get("n_imaginary_modes") == 1]
    assert rest_first, f"Expected N_imag==1 restructuring TS, got {rest_succ}"
    r_ts = rest_first[0]
    assert r_ts["ts_mechanism"] == "nanoparticle_restructuring"
    assert max(float(r_ts["endpoint_core_rms"]), float(r_ts["ts_core_rms"])) >= 0.50
    assert float(r_ts["endpoint_ads_hop"]) <= 0.25
    assert float(r_ts["ts_mode_core_weight"]) >= 0.80
    # Coupled cross-pair (core restructuring + OH hop whose saddle mode is OH-dominated) is gated out.
    coupled_rejected = [
        r
        for r in rest_results
        if r.get("status") == "failed" and r.get("ts_mechanism") == "coupled"
    ]
    assert coupled_rejected


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
@pytest.mark.slow
def test_run_go_ts_supported_nanoparticle_rigid_core_adsorbate_hop_gpu(
    tmp_path: Path,
) -> None:
    """End-to-end GPU MACE ``run_go_ts`` with ``freeze_core_geometry=True`` + ``reference_core``."""
    from scgo.calculators.torchsim_params import build_torchsim_params
    from scgo.cluster_adsorbate.constraints import prepare_atoms_for_local_relax

    surf_cfg = _pt4_oh_pt111_surface_config()
    slab = surf_cfg.slab.copy()
    n_s = len(slab)
    top_z = float(slab.positions[:, 2].max())
    xy_c = 0.5 * (np.asarray(slab.cell[0][:2]) + np.asarray(slab.cell[1][:2]))
    cx, cy = float(xy_c[0]), float(xy_c[1])

    bare_seed = slab.copy() + Atoms(
        "Pt4",
        positions=[
            [cx - 1.32, cy - 0.76, top_z + 2.22],
            [cx + 1.32, cy - 0.76, top_z + 2.22],
            [cx, cy + 1.52, top_z + 2.22],
            [cx, cy, top_z + 4.30],
        ],
    )
    prep_bare = prepare_atoms_for_local_relax(
        bare_seed,
        surface_mode=True,
        surface_config=surf_cfg,
        n_slab=n_s,
        freeze_adsorbate_internal_geometry=False,
        adsorbate_definition=None,
        adsorbate_fragment_templates=None,
    )
    relaxer = TorchSimBatchRelaxer(
        **build_torchsim_params(
            "MACE", {"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}
        ),
        device="cuda",
        dtype=torch.float64,
        force_tol=0.03,
        max_steps=250,
    )
    [(_e_ref, ref_slab_core)] = relaxer.relax_batch([prep_bare], steps=250)
    del relaxer

    out_dir = tmp_path / "rigid_pt4_oh_pt111"
    go_params = get_low_effort_torchsim_ga_params(
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        seed=42,
    )
    go_params["connectivity_factor"] = 1.55
    go_params["freeze_adsorbate_internal_geometry"] = True
    go_params["freeze_core_geometry"] = True
    go_params["reference_core"] = ref_slab_core
    go_params["optimizer_params"]["ga"]["population_size"] = 14
    go_params["optimizer_params"]["ga"]["niter"] = 3
    go_params["optimizer_params"]["ga"]["previous_search_glob"] = str(
        out_dir / "**" / "*.db"
    )

    ts_params = get_low_effort_ts_search_params(
        "MACE",
        None,
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        seed=42,
    )
    ts_params["freeze_core_geometry"] = True
    ts_params["connectivity_factor"] = 1.55
    ts_params["max_pairs"] = 3
    ts_params["neb_fmax"] = 0.05
    ts_params["torchsim_fmax"] = 0.05

    summary = run_go_ts(
        ["Pt"] * 4,
        go_params=go_params,
        ts_params=ts_params,
        seed=42,
        verbosity=0,
        output_dir=out_dir,
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        adsorbates=[_oh_fragment()],
        log_summary=False,
    )
    assert summary["ts_success_count"] >= 1, f"Expected rigid-core TS, got {summary}"
    succeeded = [r for r in summary["ts_results"] if r.get("status") == "success"]
    first_order = [r for r in succeeded if r.get("n_imaginary_modes") == 1]
    assert first_order, f"Expected N_imag==1 rigid-core TS, got {succeeded}"
    ts0 = first_order[0]
    assert ts0["ts_mechanism"] == "adsorbate_repositioning"
    assert float(ts0["endpoint_core_rms"]) < 1e-6
    assert float(ts0["ts_core_rms"]) < 1e-6
    assert float(ts0["ts_mode_core_weight"]) == pytest.approx(0.0, abs=1e-8)
    assert float(ts0["ts_mode_adsorbate_weight"]) == pytest.approx(1.0, abs=1e-8)
