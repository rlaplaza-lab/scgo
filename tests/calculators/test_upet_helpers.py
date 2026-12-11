"""Tests for UPET calculator wrapper."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest


def _patch_fake_metatomic(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_flag: bool = True,
    include_ase: bool = False,
    return_value: object = "wrapped",
) -> tuple[MagicMock, ModuleType, ModuleType | None]:
    """Install fake ``metatomic_torchsim`` (and optional ``metatomic_ase``) modules."""
    from typing import Any

    fake_metatomic = MagicMock(return_value=return_value)
    neighbors_mod: Any = ModuleType("metatomic_torchsim._neighbors")
    if include_flag:
        neighbors_mod.HAS_NVALCHEMIOPS = True
    root_mod: Any = ModuleType("metatomic_torchsim")
    root_mod.MetatomicModel = fake_metatomic
    root_mod._neighbors = neighbors_mod
    monkeypatch.setitem(sys.modules, "metatomic_torchsim", root_mod)
    monkeypatch.setitem(sys.modules, "metatomic_torchsim._neighbors", neighbors_mod)
    ase_neighbors: Any = None
    if include_ase:
        ase_neighbors = ModuleType("metatomic_ase._neighbors")
        if include_flag:
            ase_neighbors.HAS_NVALCHEMIOPS = True
        ase_root: Any = ModuleType("metatomic_ase")
        ase_root._neighbors = ase_neighbors
        monkeypatch.setitem(sys.modules, "metatomic_ase", ase_root)
        monkeypatch.setitem(sys.modules, "metatomic_ase._neighbors", ase_neighbors)
    return fake_metatomic, neighbors_mod, ase_neighbors


def test_upet_class_is_ase_calculator():
    from ase.calculators.calculator import Calculator

    from scgo.calculators.upet_helpers import UPET

    assert issubclass(UPET, Calculator)


def test_get_calculator_class_upet():
    from scgo.utils.run_helpers import get_calculator_class

    cls = get_calculator_class("UPET")
    assert cls.__name__ == "UPET"


def test_get_default_upet_params():
    pytest.importorskip("upet")
    from scgo.param_presets import get_default_upet_params

    try:
        p = get_default_upet_params()
    except ImportError as exc:
        pytest.skip(f"UPET/TorchSim relaxer could not be built in this env: {exc}")
    assert p["calculator"] == "UPET"
    assert p["calculator_kwargs"]["model_name"] == "pet-mad-s"
    assert p["calculator_kwargs"]["version"] == "1.6.0"


def test_get_ts_search_params_upet_default_torchsim_flags():
    pytest.importorskip("upet")
    from scgo.param_presets import get_ts_search_params

    ts = get_ts_search_params(
        calculator="UPET",
        calculator_kwargs={"model_name": "pet-mad-s", "version": "1.6.0"},
        system_type="gas_cluster",
    )
    assert ts["calculator"] == "UPET"
    assert ts["use_torchsim"] is True
    assert ts["use_parallel_neb"] is True


def test_parse_upet_model_and_size():
    from scgo.calculators.torchsim_helpers import _parse_upet_model_and_size
    from scgo.exceptions import SCGOValidationError

    assert _parse_upet_model_and_size("pet-mad-s") == ("pet-mad", "s")
    assert _parse_upet_model_and_size("pet-oam-xl") == ("pet-oam", "xl")
    with pytest.raises(SCGOValidationError, match="Invalid UPET model_name"):
        _parse_upet_model_and_size("pet_mad_s")


def test_prepare_atoms_for_metatomic_torchsim_zeros_non_pbc_cell():
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import (
        _prepare_atoms_for_metatomic_torchsim,
        _restore_ase_cell_from_reference,
    )

    atoms = Atoms("Pt4", positions=[[0, 0, 0]] * 4, cell=[10, 10, 10], pbc=False)
    prepared = _prepare_atoms_for_metatomic_torchsim(atoms)
    assert prepared.cell.sum() == 0.0
    relaxed = prepared.copy()
    relaxed.positions[0, 0] += 0.1
    _restore_ase_cell_from_reference(relaxed, atoms)
    assert relaxed.cell[0, 0] == 10.0
    assert list(relaxed.pbc) == [False, False, False]


def test_prepare_atoms_for_metatomic_torchsim_keeps_periodic_vectors():
    import numpy as np
    from ase import Atoms

    from scgo.calculators.torchsim_helpers import (
        _prepare_atoms_for_metatomic_torchsim,
    )

    # pbc=(True, True, False) with non-zero perpendicular components on the
    # periodic rows: only the non-periodic (z) vector row must be zeroed; the
    # periodic rows keep their full components (including off-axis terms).
    atoms = Atoms(
        "Pt4",
        positions=[[0, 0, 0]] * 4,
        cell=[[3, 0, 0.5], [0, 3, 0.4], [0, 0, 20]],
        pbc=(True, True, False),
    )
    prepared = _prepare_atoms_for_metatomic_torchsim(atoms)
    cell = np.asarray(prepared.cell.array)
    assert np.allclose(cell[0], [3, 0, 0.5]), cell[0]
    assert np.allclose(cell[1], [0, 3, 0.4]), cell[1]
    assert np.allclose(cell[2], [0, 0, 0]), cell[2]

    # pbc=(False, True, True): the rotated periodic row must not be corrupted.
    atoms2 = Atoms(
        "Pt4",
        positions=[[0, 0, 0]] * 4,
        cell=[[10, 0, 0], [2.772, 4.801, 0], [0, 0, 3]],
        pbc=(False, True, True),
    )
    prepared2 = _prepare_atoms_for_metatomic_torchsim(atoms2)
    cell2 = np.asarray(prepared2.cell.array)
    assert np.allclose(cell2[0], [0, 0, 0]), cell2[0]
    assert np.isclose(cell2[1, 0], 2.772), cell2[1, 0]
    assert np.allclose(cell2[2], [0, 0, 3]), cell2[2]
    # The non-periodic column must not have been zeroed (regression guard).
    assert not np.allclose(cell2[:, 0], [0, 0, 0]), "periodic column was zeroed"


def test_torchsim_batch_relaxer_upet_requires_model_identity():
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="upet_model_name"):
        TorchSimBatchRelaxer(model_kind="upet")


@pytest.mark.requires_upet
def test_upet_calculator_stores_resolved_device(monkeypatch):
    """K6: an explicit ``device="cpu"`` must be readable from the calculator."""
    upet_ase = pytest.importorskip("upet.ase")

    from scgo.calculators.upet_helpers import UPET

    class _FakeUPETCalculator:
        implemented_properties = ["energy", "forces"]

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(upet_ase, "UPETCalculator", _FakeUPETCalculator)

    calc = UPET(model_name="pet-mad-s", device="cpu")
    assert calc.device == "cpu"
    assert calc._inner.kwargs["device"] == "cpu"


def test_upet_extractor_uses_the_calculator_device(monkeypatch):
    """K6: the TorchSim extractor must honour the calculator's stored device."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators import upet_helpers as uh

    atomistic = object()
    meta_calc = SimpleNamespace(model=atomistic, device=None)
    inner = SimpleNamespace(calculator=meta_calc, non_conservative=False)
    calc = SimpleNamespace(_inner=inner, non_conservative=False, device="cpu")

    fake_metatomic, _, _ = _patch_fake_metatomic(monkeypatch, return_value="wrapped")
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) == "wrapped"
    assert fake_metatomic.call_args.kwargs["device"] == torch.device("cpu")


def test_upet_extractor_calls_bound_model_getter_method(monkeypatch):
    """metatomic_ase MetatomicCalculator exposes ``calc.model()`` as a method."""
    from types import SimpleNamespace

    import torch

    from scgo.calculators import upet_helpers as uh

    atomistic = object()

    class _FakeMetatomicCalc:
        device = "cpu"

        def model(self):
            return atomistic

    inner = SimpleNamespace(calculator=_FakeMetatomicCalc(), non_conservative=True)
    calc = SimpleNamespace(_inner=inner, non_conservative=False, device="cpu")

    fake_metatomic, _, _ = _patch_fake_metatomic(monkeypatch, return_value="wrapped")
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) == "wrapped"
    assert fake_metatomic.call_args.args == (atomistic,)
    assert fake_metatomic.call_args.kwargs["device"] == torch.device("cpu")
    assert fake_metatomic.call_args.kwargs["non_conservative"] is True


def test_upet_extractor_returns_none_on_invalid_device(monkeypatch):
    from types import SimpleNamespace

    from scgo.calculators import upet_helpers as uh

    meta_calc = SimpleNamespace(model=object(), device="cuda:bogus")
    calc = SimpleNamespace(
        _inner=SimpleNamespace(calculator=meta_calc, non_conservative=False),
        non_conservative=False,
        device=None,
    )
    _patch_fake_metatomic(monkeypatch)
    assert uh.try_extract_torchsim_model_from_upet_calculator(calc) is None


def test_disable_metatomic_nvalchemiops_warns_when_flag_missing(monkeypatch, caplog):
    import logging

    from scgo.calculators.upet_helpers import disable_metatomic_nvalchemiops

    _patch_fake_metatomic(monkeypatch, include_flag=False, include_ase=True)
    with caplog.at_level(logging.WARNING, logger="scgo.calculators.upet_helpers"):
        disable_metatomic_nvalchemiops()

    assert "HAS_NVALCHEMIOPS" in caplog.text


def test_disable_metatomic_nvalchemiops_disables_torchsim_and_ase(monkeypatch):
    from scgo.calculators.upet_helpers import disable_metatomic_nvalchemiops

    _, ts_neighbors, ase_neighbors = _patch_fake_metatomic(
        monkeypatch, include_flag=True, include_ase=True
    )
    assert ase_neighbors is not None

    disable_metatomic_nvalchemiops()

    assert ts_neighbors.HAS_NVALCHEMIOPS is False
    assert ase_neighbors.HAS_NVALCHEMIOPS is False
