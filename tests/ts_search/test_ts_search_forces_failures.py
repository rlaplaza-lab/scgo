import pytest
from ase import Atoms

from scgo.exceptions import SCGORuntimeError
from scgo.ts_search.transition_state import (
    _forces_from_relaxer,
    attach_singlepoint_from_relax_output,
)


class _FakeCalcRaises:
    def __init__(self, exc):
        self._exc = exc

    def get_forces(self, *args, **kwargs):
        raise self._exc


class _FakeRelaxer:
    def __init__(self, relaxed_atoms_results):
        self._results = [(0.0, a) for a in relaxed_atoms_results]

    def relax_batch(self, atoms_list, steps=0):
        _ = atoms_list, steps
        return self._results


def _make_images(n=3):
    return [Atoms("Pt", positions=[[0, 0, 0]]) for _ in range(n)]


def test_forces_from_relaxer_handles_attributeerror_from_calc():
    images = _make_images(3)
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    relaxed.calc = _FakeCalcRaises(AttributeError("no forces"))

    relaxer = _FakeRelaxer([relaxed] * len(images))
    with pytest.raises(SCGORuntimeError, match="did not return forces"):
        _forces_from_relaxer(relaxer, images)


def test_forces_from_relaxer_handles_notimplementederror_from_calc():
    images = _make_images(2)
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    relaxed.calc = _FakeCalcRaises(NotImplementedError("not implemented"))

    relaxer = _FakeRelaxer([relaxed] * len(images))
    with pytest.raises(SCGORuntimeError, match="did not return forces"):
        _forces_from_relaxer(relaxer, images)


def test_attach_singlepoint_propagates_unexpected_exceptions():
    target = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed = Atoms("Pt", positions=[[0, 0, 0]])
    relaxed.arrays.clear()
    relaxed.calc = _FakeCalcRaises(ValueError("boom"))

    with pytest.raises(ValueError, match="boom"):
        attach_singlepoint_from_relax_output(target, 0.0, relaxed, require_forces=True)
