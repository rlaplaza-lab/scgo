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


def test_upet_class_and_registry() -> None:
    from ase.calculators.calculator import Calculator

    from scgo.calculators.upet_helpers import UPET
    from scgo.utils.run_helpers import get_calculator_class

    assert issubclass(UPET, Calculator)
    assert get_calculator_class("UPET") is UPET


@pytest.mark.requires_upet
def test_get_default_upet_params(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("upet")
    import torch

    from scgo.calculators import torchsim_models as tm
    from scgo.param_presets import get_default_upet_params

    monkeypatch.setattr(
        tm, "load_default_upet_model", lambda **_k: torch.nn.Linear(1, 1)
    )
    p = get_default_upet_params()
    assert p["calculator"] == "UPET"
    assert p["calculator_kwargs"]["model_name"] == "pet-mad-s"
    assert p["calculator_kwargs"]["version"] == "1.6.0"


def test_parse_upet_model_and_size() -> None:
    from scgo.calculators.torchsim_models import parse_upet_model_and_size
    from scgo.exceptions import SCGOValidationError

    assert parse_upet_model_and_size("pet-mad-s") == ("pet-mad", "s")
    assert parse_upet_model_and_size("pet-oam-xl") == ("pet-oam", "xl")
    with pytest.raises(SCGOValidationError, match="Invalid UPET model_name"):
        parse_upet_model_and_size("pet_mad_s")


def test_torchsim_batch_relaxer_upet_requires_model_identity() -> None:
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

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
    monkeypatch.setattr(uh, "ensure_mace_uma_not_both_installed", lambda: None)

    calc = uh.UPET(model_name="pet-mad-s", device="cpu")
    assert calc.device == "cpu"
    assert calc._inner is not None
    assert calc._inner.kwargs["device"] == "cpu"  # type: ignore[attr-defined]


def test_upet_extractor_uses_the_calculator_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The TorchSim extractor honors the calculator's stored device."""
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


def test_upet_extractor_calls_bound_model_getter_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """metatomic_ase MetatomicCalculator exposes ``calc.model()`` as a method."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators import upet_helpers as uh

    atomistic = object()

    class _FakeMetatomicCalc:
        device = "cpu"

        def model(self) -> object:
            return atomistic

    inner = SimpleNamespace(calculator=_FakeMetatomicCalc(), non_conservative=True)
    calc: Any = SimpleNamespace(_inner=inner, non_conservative=False, device="cpu")

    fake_metatomic, _, _ = _patch_fake_metatomic(monkeypatch, return_value="wrapped")
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) == "wrapped"
    assert fake_metatomic.call_args.args == (atomistic,)
    assert fake_metatomic.call_args.kwargs["device"] == torch.device("cpu")
    assert fake_metatomic.call_args.kwargs["non_conservative"] is True


def test_upet_extractor_returns_none_on_invalid_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from scgo.calculators import upet_helpers as uh

    meta_calc = SimpleNamespace(model=object(), device="cuda:bogus")
    calc: Any = SimpleNamespace(
        _inner=SimpleNamespace(calculator=meta_calc, non_conservative=False),
        non_conservative=False,
        device=None,
    )
    _patch_fake_metatomic(monkeypatch)
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) is None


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
    for pbc_in in (True, [True, True, False]):
        st_alt = SimpleNamespace(
            positions=torch.zeros((1, 3), dtype=torch.float64),
            atomic_numbers=torch.tensor([78]),
            system_idx=torch.tensor([0]),
            cell=orig_col_cells[:1].clone(),
            row_vector_cell=orig_col_cells[:1].mT,
            pbc=pbc_in,
        )
        _FakeMetatomicModel().forward(st_alt)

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

    # Version-gated self-disable: when metatomic-torchsim >= 0.1.9 is reported, patch skips.
    class _UpstreamUpdatedModel:
        def forward(self, state: Any) -> bool:
            return bool(state.pbc.ndim == 1)

    orig_forward = _UpstreamUpdatedModel.forward
    model_mod.__file__ = "/fake/metatomic_torchsim/_model.py"
    model_mod.MetatomicModel = _UpstreamUpdatedModel
    monkeypatch.setattr(
        "scgo.calculators.upet_helpers.package_version_at_least",
        lambda pkg, _ver: pkg == "metatomic-torchsim",
    )
    ensure_metatomic_torchsim_compat()
    assert _UpstreamUpdatedModel.forward is orig_forward
    assert getattr(_UpstreamUpdatedModel, "_scgo_pbc_compat", False) is True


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

    mm_nc = SimpleNamespace(**{**mm_cons.__dict__, "_nc_forces": True})
    h_nc = uh.compute_metatomic_analytical_hessian(mm_nc, atoms)
    blk_nc = np.array([[5.0, 0.1, 0.0], [0.1, 3.0, 0.0], [0.0, 0.0, 6.0]])
    expected_nc = np.block([[blk_nc, -blk_nc], [-blk_nc, blk_nc]])
    np.testing.assert_allclose(h_nc, expected_nc, atol=1e-12)
    assert uh.compute_metatomic_analytical_hessian(mm_cons, Atoms()).shape == (0, 0)

    shell = uh.UPET.__new__(uh.UPET)
    shell.atoms = None
    shell._hessian_mm = None
    with pytest.raises(SCGOConfigurationError, match="Atoms object must be provided"):
        shell.get_hessian()
    assert shell.get_hessian(Atoms()).shape == (0, 0)
    monkeypatch.setattr(
        uh, "try_extract_torchsim_model_from_upet_calculator", lambda _c: None
    )
    with pytest.raises(
        SCGOConfigurationError, match="Could not extract MetatomicModel"
    ):
        shell.get_hessian(atoms)
    monkeypatch.setattr(
        uh, "try_extract_torchsim_model_from_upet_calculator", lambda _c: mm_cons
    )
    np.testing.assert_allclose(shell.get_hessian(atoms), expected_cons, atol=1e-12)

    with pytest.MonkeyPatch.context() as mp_missing:
        mp_missing.setitem(sys.modules, "metatomic.torch", None)
        with pytest.raises(SCGOConfigurationError, match="upet is not installed"):
            uh.compute_metatomic_analytical_hessian(mm_cons, atoms)
