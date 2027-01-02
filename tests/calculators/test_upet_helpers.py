"""Tests for UPET calculator wrapper."""

from __future__ import annotations

import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.calculators.conftest import patch_module_tree


def _patch_fake_metatomic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_flag: bool = True,
    include_ase: bool = False,
    return_value: object = "wrapped",
) -> tuple[MagicMock, Any, Any]:
    """Install fake ``metatomic_torchsim`` (and optional ``metatomic_ase``) modules."""
    fake_metatomic = MagicMock(return_value=return_value)
    flag_attrs = {"HAS_NVALCHEMIOPS": True} if include_flag else {}
    specs: dict[str, dict[str, Any]] = {
        "metatomic_torchsim": {"MetatomicModel": fake_metatomic},
        "metatomic_torchsim._neighbors": dict(flag_attrs),
    }
    if include_ase:
        specs["metatomic_ase._neighbors"] = dict(flag_attrs)
    mods = patch_module_tree(monkeypatch, specs)
    return (
        fake_metatomic,
        mods["metatomic_torchsim._neighbors"],
        mods.get("metatomic_ase._neighbors"),
    )


def test_upet_registry_defaults_parsing_and_relaxer_validation() -> None:
    from ase.calculators.calculator import Calculator

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.calculators.torchsim_models import parse_upet_model_and_size
    from scgo.calculators.upet_helpers import UPET
    from scgo.exceptions import SCGOValidationError
    from scgo.param_presets import get_default_params
    from scgo.utils.run_helpers import get_calculator_class

    assert issubclass(UPET, Calculator)
    assert get_calculator_class("UPET") is UPET

    p = get_default_params("UPET")
    assert p["calculator"] == "UPET"
    assert p["calculator_kwargs"]["model_name"] == "pet-mad-s"
    assert p["calculator_kwargs"]["version"] == "1.6.0"

    assert parse_upet_model_and_size("pet-mad-s") == ("pet-mad", "s")
    assert parse_upet_model_and_size("pet-oam-xl") == ("pet-oam", "xl")
    with pytest.raises(SCGOValidationError, match="Invalid UPET model_name"):
        parse_upet_model_and_size("pet_mad_s")
    with pytest.raises(SCGOValidationError, match="upet_model_name"):
        TorchSimBatchRelaxer(model_kind="upet")


def test_upet_calculator_stores_resolved_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``device="cpu"`` must be readable from the calculator."""
    from scgo.calculators import upet_helpers as uh

    class _FakeUPETCalculator:
        implemented_properties = ["energy", "forces"]

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    patch_module_tree(
        monkeypatch, {"upet.ase": {"UPETCalculator": _FakeUPETCalculator}}
    )
    monkeypatch.setattr(uh, "ensure_single_mlip_stack_installed", lambda: None)

    calc = uh.UPET(model_name="pet-mad-s", device="cpu")
    assert calc.device == "cpu"
    assert calc._inner is not None
    assert calc._inner.kwargs["device"] == "cpu"  # type: ignore[attr-defined]


def test_upet_extractor_device_getter_and_invalid_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extractor honors calculator device, bound ``model()`` getter, and returns None on invalid device."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators import upet_helpers as uh

    atomistic = object()
    meta_calc = SimpleNamespace(model=atomistic, device=None)
    inner = SimpleNamespace(calculator=meta_calc, non_conservative=False)
    calc: Any = SimpleNamespace(_inner=inner, non_conservative=False, device="cpu")

    fake_metatomic, neighbors_mod, _ = _patch_fake_metatomic(
        monkeypatch, return_value="wrapped"
    )
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) == "wrapped"
    assert fake_metatomic.call_args.args == (atomistic,)
    assert fake_metatomic.call_args.kwargs["device"] == torch.device("cpu")
    assert neighbors_mod.HAS_NVALCHEMIOPS is True

    calc_missing: Any = SimpleNamespace(_inner=SimpleNamespace())
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc_missing) is None

    class _FakeMetatomicCalc:
        device = "cpu"

        def model(self) -> object:
            return atomistic

    calc_getter: Any = SimpleNamespace(
        _inner=SimpleNamespace(calculator=_FakeMetatomicCalc(), non_conservative=True),
        non_conservative=False,
        device="cpu",
    )
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc_getter) == "wrapped"
    assert fake_metatomic.call_args.args == (atomistic,)
    assert fake_metatomic.call_args.kwargs["non_conservative"] is True

    calc_bad_dev: Any = SimpleNamespace(
        _inner=SimpleNamespace(
            calculator=SimpleNamespace(model=object(), device="cuda:bogus"),
            non_conservative=False,
        ),
        non_conservative=False,
        device=None,
    )
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc_bad_dev) is None


def test_ensure_metatomic_torchsim_compat_routes_mixed_pbc_to_vesin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed-PBC 2D slabs on CUDA route to vesin while 0D/3D CUDA stay on nvalchemiops."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators.upet_helpers import ensure_metatomic_torchsim_compat

    calls: list[str] = []

    def _nvalchemi(systems: Any, requested_options: Any) -> Any:
        _ = requested_options
        calls.append("nvalchemi")
        return systems

    def _vesin(systems: Any, calculators: Any) -> Any:
        if calculators:
            calls.append(f"vesin:{calculators[0]}")
        return systems

    class _FakeAllNeighborsCalculator:
        _full_nl_options = ["full"]
        _full_vesin_calculators = ["full"]
        _half_vesin_calculators = ["half"]

        def compute(self, systems: Any) -> Any:
            return systems

    _, ts_neighbors, ase_neighbors = _patch_fake_metatomic(
        monkeypatch, include_flag=True, include_ase=True
    )
    assert ase_neighbors is not None
    nl_seen: list[tuple[bool, bool, bool]] = []

    def _raw_nl(
        positions: Any,
        cutoff: Any,
        *args: Any,
        cell: Any = None,
        pbc: Any = None,
        **kwargs: Any,
    ) -> tuple[str]:
        _ = (cutoff, args, kwargs)
        nl_seen.append(
            (positions.is_contiguous(), cell.is_contiguous(), pbc.is_contiguous())
        )
        return ("ok",)

    for mod in (ts_neighbors, ase_neighbors):
        mod.AllNeighborsCalculator = type(
            "AllNeighborsCalculator", (_FakeAllNeighborsCalculator,), {}
        )
        mod._compute_requested_neighbors_nvalchemi = _nvalchemi
        mod._compute_requested_neighbors_vesin = _vesin
        mod.nvalchemi_neighbor_list = _raw_nl

    ensure_metatomic_torchsim_compat()

    # Non-contiguous transposed tensors are made contiguous for Warp/nvalchemiops.
    nc_pos = torch.zeros((3, 2), dtype=torch.float64).T
    nc_cell = torch.eye(3, dtype=torch.float64).T
    nc_pbc = torch.tensor([[True, False, True], [False, True, False]]).T[0]
    assert not nc_pos.is_contiguous() and not nc_cell.is_contiguous()
    ts_neighbors.nvalchemi_neighbor_list(nc_pos, 5.0, cell=nc_cell, pbc=nc_pbc)
    assert nl_seen == [(True, True, True)]

    # Positional cell/pbc arguments are made contiguous without duplicate kwargs.
    pos_seen: list[tuple[bool, bool, bool]] = []

    def _raw_nl_positional(
        positions: Any,
        cutoff: Any,
        cell: Any = None,
        pbc: Any = None,
    ) -> tuple[str]:
        _ = cutoff
        pos_seen.append(
            (positions.is_contiguous(), cell.is_contiguous(), pbc.is_contiguous())
        )
        return ("ok",)

    pos_mod = SimpleNamespace(
        _compute_requested_neighbors_nvalchemi=_nvalchemi,
        nvalchemi_neighbor_list=_raw_nl_positional,
    )
    monkeypatch.setitem(sys.modules, "_fake_pos_nl_mod", pos_mod)
    from scgo.calculators.upet_helpers import _patch_metatomic_neighbors_module

    _patch_metatomic_neighbors_module("_fake_pos_nl_mod")
    pos_mod.nvalchemi_neighbor_list(nc_pos, 5.0, nc_cell, nc_pbc)
    assert pos_seen == [(True, True, True)]

    calc = ts_neighbors.AllNeighborsCalculator()
    cuda_dev = SimpleNamespace(type="cuda")
    sys_0d = SimpleNamespace(device=cuda_dev, pbc=torch.tensor([False, False, False]))
    sys_3d = SimpleNamespace(device=cuda_dev, pbc=torch.tensor([True, True, True]))
    sys_2d = SimpleNamespace(device=cuda_dev, pbc=torch.tensor([True, True, False]))

    calls.clear()
    calc.compute([sys_0d, sys_3d])
    assert calls == ["nvalchemi", "vesin:half"]

    calls.clear()
    calc.compute([sys_2d])
    assert calls == ["vesin:full", "vesin:half"]

    # Non-CUDA systems short-circuit on host device.type check without touching pbc.
    calls.clear()
    sys_cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"), pbc=None)
    calc.compute([sys_0d, sys_cpu])
    assert calls == ["vesin:full", "vesin:half"]

    # Version-gated self-disable: when metatomic-ase >= 0.1.5 is reported, patch skips.
    class _UpstreamUpdatedCalc:
        def compute(self, systems: Any) -> list[Any]:
            return [system.pbc for system in systems]

    orig_compute = _UpstreamUpdatedCalc.compute
    ase_neighbors.__file__ = "/fake/metatomic_ase/_neighbors.py"
    ase_neighbors.AllNeighborsCalculator = _UpstreamUpdatedCalc
    monkeypatch.setattr(
        "scgo.calculators.upet_helpers.package_version_at_least",
        lambda pkg, _ver: pkg == "metatomic-ase",
    )
    ensure_metatomic_torchsim_compat()
    assert _UpstreamUpdatedCalc.compute is orig_compute
    assert getattr(_UpstreamUpdatedCalc, "_scgo_mixed_pbc_compat", False) is True


def test_ensure_metatomic_torchsim_compat_handles_2d_simstate_pbc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compat wrapper slices (n_systems, 3) SimState.pbc and zeroes non-periodic rows."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators.upet_helpers import ensure_metatomic_torchsim_compat

    built_systems: list[dict[str, torch.Tensor]] = []

    def _fake_system(*, positions: Any, types: Any, cell: Any, pbc: Any) -> Any:
        assert cell.is_contiguous(), (
            "System.cell must be contiguous for Warp/nvalchemiops"
        )
        built_systems.append(
            {
                "positions": positions.clone(),
                "types": types.clone(),
                "cell": cell.clone(),
                "pbc": pbc.clone(),
            }
        )
        return SimpleNamespace(positions=positions, cell=cell, pbc=pbc)

    class _FakeMetatomicModel:
        def forward(self, state: Any) -> dict[str, Any]:
            n_sys = (
                state.n_systems
                if getattr(state, "n_systems", None) is not None
                else len(state.row_vector_cell)
            )
            for idx in range(n_sys):
                cell_i = (
                    state.row_vector_cell[idx]
                    if state.cell is not None
                    else torch.zeros((3, 3), dtype=state.positions.dtype)
                )
                model_mod.System(
                    positions=state.positions[state.system_idx == idx],
                    types=state.atomic_numbers[state.system_idx == idx],
                    cell=cell_i,
                    pbc=state.pbc,
                )
            return {"energy": torch.zeros(n_sys)}

    mods = patch_module_tree(
        monkeypatch,
        {
            "metatomic_torchsim._model": {
                "System": _fake_system,
                "MetatomicModel": _FakeMetatomicModel,
            }
        },
    )
    model_mod: Any = mods["metatomic_torchsim._model"]

    ensure_metatomic_torchsim_compat()

    row_cells = torch.tensor(
        [
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            [[3.0, 0.0, 0.5], [0.0, 3.0, 0.4], [0.0, 0.0, 20.0]],
        ],
        dtype=torch.float64,
    )
    orig_col_cells = row_cells.mT.contiguous()
    assert not orig_col_cells.mT[0].is_contiguous()
    fake_state = SimpleNamespace(
        positions=torch.zeros((2, 3), dtype=torch.float64),
        atomic_numbers=torch.tensor([78, 78]),
        system_idx=torch.tensor([0, 1]),
        n_systems=2,
        cell=orig_col_cells.clone(),
        row_vector_cell=orig_col_cells.mT,
        pbc=torch.tensor([[False, False, False], [True, True, False]]),
    )

    _FakeMetatomicModel().forward(fake_state)

    assert len(built_systems) == 2
    assert built_systems[0]["pbc"].tolist() == [False, False, False]
    assert float(built_systems[0]["cell"].abs().sum()) == 0.0
    assert built_systems[1]["pbc"].tolist() == [True, True, False]
    assert torch.allclose(
        built_systems[1]["cell"][0],
        torch.tensor([3.0, 0.0, 0.5], dtype=torch.float64),
    )
    assert torch.allclose(
        built_systems[1]["cell"][2],
        torch.zeros(3, dtype=torch.float64),
    )
    # Caller's SimState.cell must remain untouched.
    assert torch.equal(fake_state.cell, orig_col_cells)

    # Scalar bool and sequence pbc inputs also normalize cleanly.
    for pbc_in, exp_pbc in (
        (True, [True, True, True]),
        ([True, True, False], [True, True, False]),
    ):
        st_alt = SimpleNamespace(
            positions=torch.zeros((1, 3), dtype=torch.float64),
            atomic_numbers=torch.tensor([78]),
            system_idx=torch.tensor([0]),
            n_systems=1,
            cell=orig_col_cells[:1].clone(),
            row_vector_cell=orig_col_cells[:1].mT,
            pbc=pbc_in,
        )
        _FakeMetatomicModel().forward(st_alt)
        assert built_systems[-1]["pbc"].tolist() == exp_pbc

    # cell=None with n_systems present must not access row_vector_cell.
    class _NoCellState:
        positions = torch.zeros((2, 3), dtype=torch.float64)
        atomic_numbers = torch.tensor([78, 78])
        system_idx = torch.tensor([0, 1])
        n_systems = 2
        cell = None
        pbc = torch.tensor([[False, False, False], [False, False, False]])

        @property
        def row_vector_cell(self) -> Any:
            raise AssertionError("row_vector_cell must not be accessed when cell=None")

    built_systems.clear()
    _FakeMetatomicModel().forward(_NoCellState())
    assert len(built_systems) == 2

    # cell=None passed explicitly to System(..., cell=None) must not crash on None * pbc.
    none_cells_seen: list[Any] = []

    def _fake_system_none_cell(
        positions: Any, types: Any, cell: Any = None, pbc: Any = None
    ) -> Any:
        none_cells_seen.append((cell, pbc.tolist()))
        return SimpleNamespace(positions=positions, types=types, cell=cell, pbc=pbc)

    class _NoneCellModel:
        def forward(self, state: Any) -> dict[str, Any]:
            model_mod_nc.System(
                positions=state.positions,
                types=state.atomic_numbers,
                cell=None,
                pbc=state.pbc,
            )
            model_mod_nc.System(state.positions, state.atomic_numbers, None, state.pbc)
            return {"energy": torch.zeros(1)}

    with pytest.MonkeyPatch.context() as mp_nc:
        mods_nc = patch_module_tree(
            mp_nc,
            {
                "metatomic_torchsim._model": {
                    "System": _fake_system_none_cell,
                    "MetatomicModel": _NoneCellModel,
                }
            },
        )
        model_mod_nc: Any = mods_nc["metatomic_torchsim._model"]
        ensure_metatomic_torchsim_compat()
        _NoneCellModel().forward(
            SimpleNamespace(
                positions=torch.zeros((1, 3), dtype=torch.float64),
                atomic_numbers=torch.tensor([78]),
                n_systems=2,
                cell=None,
                pbc=torch.tensor([[False, False, False], [True, True, False]]),
            )
        )
    assert none_cells_seen == [
        (None, [False, False, False]),
        (None, [True, True, False]),
    ]

    # Version-gated self-disable: when metatomic-torchsim >= 0.1.9 is reported,
    # 2D PBC shim and mixed-PBC compute patch skip, while contiguous Warp cell wrap stays active.
    class _UpstreamUpdatedModel:
        def forward(self, state: Any) -> bool:
            return bool(state.pbc.ndim == 1)

    class _UpstreamNeighborsCalc:
        def compute(self, systems: Any) -> Any:
            return systems

    orig_forward = _UpstreamUpdatedModel.forward
    orig_compute = _UpstreamNeighborsCalc.compute
    seen_cell_contig: list[bool] = []

    def _fake_nl(positions: Any, cutoff: float, cell: Any, pbc: Any) -> None:
        _ = (positions, cutoff, pbc)
        seen_cell_contig.append(bool(cell.is_contiguous()))

    model_mod.__file__ = "/fake/metatomic_torchsim/_model.py"
    model_mod.MetatomicModel = _UpstreamUpdatedModel
    with pytest.MonkeyPatch.context() as mp_up:
        nb_mods = patch_module_tree(
            mp_up,
            {
                "metatomic_torchsim._neighbors": {
                    "__file__": "/fake/metatomic_torchsim/_neighbors.py",
                    "AllNeighborsCalculator": _UpstreamNeighborsCalc,
                    "_compute_requested_neighbors_nvalchemi": lambda **kw: kw,
                    "nvalchemi_neighbor_list": _fake_nl,
                }
            },
        )
        mp_up.setattr(
            "scgo.calculators.upet_helpers.package_version_at_least",
            lambda pkg, _ver: pkg == "metatomic-torchsim",
        )
        ensure_metatomic_torchsim_compat()
        assert _UpstreamUpdatedModel.forward is orig_forward
        assert getattr(_UpstreamUpdatedModel, "_scgo_pbc_compat", False) is True
        assert _UpstreamNeighborsCalc.compute is orig_compute
        assert getattr(_UpstreamNeighborsCalc, "_scgo_mixed_pbc_compat", False) is True
        non_contig_cell = torch.eye(3).unsqueeze(0).transpose(-2, -1)
        assert not non_contig_cell.is_contiguous()
        nb_mods["metatomic_torchsim._neighbors"].nvalchemi_neighbor_list(
            torch.zeros((2, 3)),
            5.0,
            non_contig_cell,
            torch.ones((1, 3), dtype=torch.bool),
        )
    assert seen_cell_contig == [True]


def test_compute_metatomic_analytical_hessian_conservative_and_nc_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Analytical UPET Hessian matches exact d²E/dx² (conservative) and symmetrized -dF/dx (NC)."""
    from types import SimpleNamespace

    import numpy as np
    import torch
    from ase import Atoms

    from scgo.calculators import upet_helpers as uh
    from scgo.exceptions import SCGOConfigurationError

    patch_module_tree(
        monkeypatch,
        {
            "metatomic.torch": {
                "System": lambda *, positions, types, cell, pbc: SimpleNamespace(
                    positions=positions, types=types, cell=cell, pbc=pbc
                )
            }
        },
    )

    class _ToyAtomistic(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_parameter("_dummy", torch.nn.Parameter(torch.tensor(1.0)))

        def forward(
            self, *, systems: Any, options: Any, check_consistency: Any
        ) -> dict[str, Any]:
            _ = (options, check_consistency)
            p = systems[0].positions
            dr = p[1] - p[0]
            e = (
                2.5 * (dr[0] - 1.2) ** 2 + 1.5 * dr[1] ** 2 + 3.0 * dr[2] ** 2
            ).reshape(1, 1)
            # Non-conservative direct force with slight antisymmetric curl term:
            f0 = torch.stack(
                [
                    5.0 * (dr[0] - 1.2) + 0.2 * dr[1],
                    3.0 * dr[1],
                    6.0 * dr[2],
                ]
            )
            f_nc = torch.stack([f0, -f0], dim=0)
            return {
                "energy": SimpleNamespace(block=lambda: SimpleNamespace(values=e)),
                "nc_forces": SimpleNamespace(
                    block=lambda: SimpleNamespace(values=f_nc)
                ),
            }

    toy_mod = _ToyAtomistic()
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [1.35, 0.1, -0.2]])

    mm_cons = SimpleNamespace(
        _device=torch.device("cpu"),
        _dtype=torch.float64,
        _nl_calculators=SimpleNamespace(compute=lambda *, systems: systems),
        _model=toy_mod,
        _evaluation_options=None,
        _nc_forces=False,
        _energy_key="energy",
        _nc_forces_key="nc_forces",
    )
    h_cons = uh.compute_metatomic_analytical_hessian(mm_cons, atoms)
    assert h_cons.shape == (6, 6)
    diag_blk = np.diag([5.0, 3.0, 6.0])
    expected_cons = np.block([[diag_blk, -diag_blk], [-diag_blk, diag_blk]])
    np.testing.assert_allclose(h_cons, expected_cons, atol=1e-12)

    # Works even when called inside torch.inference_mode().
    with torch.inference_mode():
        h_infer = uh.compute_metatomic_analytical_hessian(mm_cons, atoms)
    np.testing.assert_allclose(h_infer, expected_cons, atol=1e-12)

    mm_nc = SimpleNamespace(**{**mm_cons.__dict__, "_nc_forces": True})
    h_nc = uh.compute_metatomic_analytical_hessian(mm_nc, atoms)
    blk_nc = np.array([[5.0, 0.1, 0.0], [0.1, 3.0, 0.0], [0.0, 0.0, 6.0]])
    expected_nc = np.block([[blk_nc, -blk_nc], [-blk_nc, blk_nc]])
    np.testing.assert_allclose(h_nc, expected_nc, atol=1e-12)
    assert uh.compute_metatomic_analytical_hessian(mm_cons, Atoms()).shape == (0, 0)

    # Non-zero-mean non-conservative forces must yield exact unbiased -dF/dx (no mean-shift bias).
    class _AsymForceAtomistic(torch.nn.Module):
        def forward(self, systems, options, check_consistency=False):
            pos = systems[0].positions
            dr = pos[1] - pos[0]
            f0 = torch.stack([5.0 * dr[0], 3.0 * dr[1], 6.0 * dr[2]])
            f1 = -0.5 * f0  # intentionally non-zero mean
            f_nc = torch.stack([f0, f1], dim=0)
            return {
                "nc_forces": SimpleNamespace(
                    block=lambda: SimpleNamespace(values=f_nc)
                ),
            }

    mm_nc_asym = SimpleNamespace(
        **{**mm_cons.__dict__, "_model": _AsymForceAtomistic(), "_nc_forces": True}
    )
    h_asym = uh.compute_metatomic_analytical_hessian(mm_nc_asym, atoms)
    # Raw -dF/dx: rows 0..2 = [+D, -D], rows 3..5 = [-0.5*D, +0.5*D]; symmetrized off-diag = -0.75*D.
    expected_asym = np.block(
        [[diag_blk, -0.75 * diag_blk], [-0.75 * diag_blk, 0.5 * diag_blk]]
    )
    np.testing.assert_allclose(h_asym, expected_asym, atol=1e-12)

    shell = uh.UPET.__new__(uh.UPET)
    shell.atoms = None
    shell._hessian_mm = None
    shell._inner = None
    with pytest.raises(SCGOConfigurationError, match="Atoms object must be provided"):
        shell.get_hessian()
    assert shell.get_hessian(Atoms()).shape == (0, 0)
    monkeypatch.setattr(
        uh, "try_extract_torchsim_model_from_upet_calculator", lambda _c: None
    )
    with pytest.raises(NotImplementedError, match="Could not extract MetatomicModel"):
        shell.get_hessian(atoms)
    from scgo.utils.vibrations import try_analytical_hessian

    assert try_analytical_hessian(atoms, shell) is None
    monkeypatch.setattr(
        uh, "try_extract_torchsim_model_from_upet_calculator", lambda _c: mm_cons
    )
    np.testing.assert_allclose(shell.get_hessian(atoms), expected_cons, atol=1e-12)

    with pytest.MonkeyPatch.context() as mp_missing:
        mp_missing.setitem(sys.modules, "metatomic.torch", None)
        with pytest.raises(SCGOConfigurationError, match="upet is not installed"):
            uh.compute_metatomic_analytical_hessian(mm_cons, atoms)


def test_parse_upet_model_and_size_validation_and_normalization() -> None:
    """parse_upet_model_and_size rejects missing/empty prefixes and lowercases size."""
    from scgo.calculators.torchsim_models import parse_upet_model_and_size
    from scgo.exceptions import SCGOValidationError

    for bad, pattern in (
        ("pet-mad", "Invalid UPET model_name 'pet-mad'; expected '<model>-<size>'"),
        ("-s", "Invalid UPET model_name '-s'; expected '<model>-<size>'"),
        ("  -s", "Invalid UPET model_name '  -s'; expected '<model>-<size>'"),
        (
            "pet-mad-huge",
            "Invalid UPET model_name 'pet-mad-huge'; expected '<model>-<size>'",
        ),
    ):
        with pytest.raises(SCGOValidationError, match=pattern):
            parse_upet_model_and_size(bad)
    assert parse_upet_model_and_size("pet-mad-S") == ("pet-mad", "s")
