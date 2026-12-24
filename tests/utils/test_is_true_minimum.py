"""Tests for true minimum detection and multi-process Hessian safety."""

from __future__ import annotations

import concurrent.futures
import glob
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import LBFGS
from ase.vibrations import Vibrations

from scgo.utils.helpers import (
    is_true_minimum,
    perform_local_relaxation,
    resolve_imag_freq_threshold,
)

# (symbol, initial bond length, relax?) — relaxed dimers are true minima,
# the compressed unrelaxed one fails the force check.
CASES: list[tuple[str, float, bool]] = [
    ("Pt", 2.6, True),
    ("Ag", 2.8, True),
    ("Cu", 2.4, True),
    ("Au", 2.7, True),
    ("Pt", 1.2, False),
    ("Ag", 1.2, False),
]


def _build(case: tuple[str, float, bool]) -> Atoms:
    symbol, distance, relax = case
    atoms = Atoms(f"{symbol}2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, distance]])
    if relax:
        perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.005, steps=100)
    return atoms


def _check_case(case: tuple[str, float, bool]) -> bool:
    """Top-level worker (must be picklable for ProcessPoolExecutor)."""
    atoms = _build(case)
    return is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )


def _vib_leftovers() -> list[str]:
    patterns = [
        os.path.join(os.getcwd(), "vib_check*"),
        os.path.join(os.getcwd(), "vib*.json"),
        os.path.join(tempfile.gettempdir(), "scgo_vib_*"),
    ]
    found: list[str] = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    return found


class MockVibrationsSaddle:
    def __init__(
        self,
        atoms: Atoms,
        name: str | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.atoms = atoms
        self.indices = indices

    def run(self) -> None:
        pass

    def get_frequencies(self) -> np.ndarray:
        return np.array([-100.0, 0.0, 0.0, 50.0, 100.0, 150.0])

    def clean(self) -> None:
        pass


class MockVibrationsTrueMinimum:
    def __init__(
        self,
        atoms: Atoms,
        name: str | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.atoms = atoms
        self.indices = indices

    def run(self) -> None:
        pass

    def get_frequencies(self) -> np.ndarray:
        return np.array([-0.1, 0.0, 0.1, 50.0, 100.0, 150.0])

    def clean(self) -> None:
        pass


class MockVibrationsImaginary:
    """ASE returns *complex* frequencies for imaginary modes (e.g. ``0+965j``)."""

    def __init__(
        self,
        atoms: Atoms,
        name: str | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.atoms = atoms
        self.indices = indices

    def run(self) -> None:
        pass

    def get_frequencies(self) -> np.ndarray:
        return np.array([0 + 965j, 0 + 0j, 0 + 0j, 50 + 0j, 100 + 0j, 150 + 0j])

    def clean(self) -> None:
        pass


class MockVibrationsComplexRealMinimum:
    """Complex dtype but no imaginary modes: still a true minimum."""

    def __init__(
        self,
        atoms: Atoms,
        name: str | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.atoms = atoms
        self.indices = indices

    def run(self) -> None:
        pass

    def get_frequencies(self) -> np.ndarray:
        return np.array([-0.1 + 0j, 0 + 0j, 0.1 + 0j, 50 + 0j, 100 + 0j, 150 + 0j])

    def clean(self) -> None:
        pass


class MockVibrationsCapture:
    """Records the ``indices`` kwarg passed to ``Vibrations`` and returns a spectrum."""

    last_indices: Any = None
    call_count: int = 0

    def __init__(
        self,
        atoms: Atoms,
        name: str | None = None,
        indices: list[int] | None = None,
    ) -> None:
        self.atoms = atoms
        MockVibrationsCapture.last_indices = indices
        MockVibrationsCapture.call_count += 1

    def run(self) -> None:
        pass

    def get_frequencies(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 50.0, 100.0, 150.0])

    def clean(self) -> None:
        pass


@pytest.mark.parametrize(
    "mock_cls,expected",
    [
        (MockVibrationsImaginary, False),
        (MockVibrationsSaddle, False),
        (MockVibrationsComplexRealMinimum, True),
        (MockVibrationsTrueMinimum, True),
    ],
)
def test_is_true_minimum_via_vibrations_mock(
    monkeypatch: pytest.MonkeyPatch, mock_cls: type[Any], expected: bool
) -> None:
    """Mocked vibration spectra drive the Hessian-based minimum verdict."""
    atoms = Atoms(["Pt", "Pt"], positions=[[0, 0, 0], [0, 0, 2.5]])
    atoms.calc = EMT()
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.01, steps=20)

    monkeypatch.setattr("scgo.utils.helpers.Vibrations", mock_cls)

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )
    assert is_min is expected


def test_is_true_minimum_high_forces() -> None:
    atoms = Atoms(["Pt", "Pt"], positions=[[0, 0, 0], [0, 0, 1.0]])
    atoms.calc = EMT()

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.01,
        check_hessian=False,
    )
    assert is_min is False


def test_is_true_minimum_hessian_skipped() -> None:
    atoms = Atoms(["Pt"], positions=[[0, 0, 0]])
    atoms.calc = EMT()

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=False,
    )
    assert is_min is True


@pytest.mark.slow
def test_is_true_minimum_real_hessian(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    atoms = Atoms(["Pt", "Pt"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    calc = EMT()

    perform_local_relaxation(
        atoms,
        calculator=calc,
        optimizer=LBFGS,
        fmax=0.05,
        steps=50,
    )

    is_min = is_true_minimum(
        atoms,
        calculator=calc,
        fmax_threshold=0.1,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )

    assert is_min is True
    atoms.calc = calc
    vib = Vibrations(atoms, name="vib_modes")
    try:
        vib.run()
        freqs = vib.get_frequencies()
    finally:
        vib.clean()

    moi = atoms.get_moments_of_inertia(vectors=False)
    is_linear = any(np.isclose(moi, 0, atol=1e-5))
    expected_zero_modes = 5 if is_linear else 6

    near_zero_count = int(np.sum(np.abs(freqs) < 1.0))
    assert near_zero_count >= expected_zero_modes


@pytest.mark.slow
def test_is_true_minimum_fmax_threshold_variations() -> None:
    """Test various fmax_threshold values."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.0]])
    atoms.calc = EMT()

    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.1, steps=5)

    is_min_strict = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.001,
        check_hessian=False,
    )
    is_min_moderate = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.1,
        check_hessian=False,
    )
    is_min_loose = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=1.0,
        check_hessian=False,
    )

    assert is_min_strict is False
    assert is_min_moderate is True
    assert is_min_loose is True


def test_is_true_minimum_imag_freq_threshold_variations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test various imag_freq_threshold values with mocked vibrations."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    atoms.calc = EMT()
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.01, steps=10)

    class MockVibrationsSmallImag:
        def __init__(
            self,
            atoms: Atoms,
            name: str | None = None,
            indices: list[int] | None = None,
        ) -> None:
            self.atoms = atoms
            self.indices = indices

        def run(self) -> None:
            pass

        def get_frequencies(self) -> np.ndarray:
            return np.array([-5.0, 0.0, 0.0, 50.0, 100.0, 150.0])

        def clean(self) -> None:
            pass

    monkeypatch.setattr("scgo.utils.helpers.Vibrations", MockVibrationsSmallImag)

    is_min_strict = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=1.0,
    )
    assert is_min_strict is False

    is_min_loose = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=10.0,
    )
    assert is_min_loose is True


def test_is_true_minimum_single_atom_edge_case() -> None:
    """Test single atom - edge case with no vibrations."""
    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.calc = EMT()

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.01,
        check_hessian=False,
    )
    assert is_min is True


def test_is_true_minimum_pathological_geometry_close_atoms() -> None:
    """Test pathological geometry with very close atoms."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 0.1]])
    atoms.calc = EMT()

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.01,
        check_hessian=False,
    )
    assert is_min is False


def test_is_true_minimum_pathological_geometry_overlapping_atoms() -> None:
    """Test pathological geometry with overlapping atoms."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 0.01]])
    atoms.calc = EMT()

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.1,
        check_hessian=False,
    )
    assert is_min is False


def test_is_true_minimum_force_threshold_boundary() -> None:
    """Test force threshold boundary conditions."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.0]])
    atoms.calc = EMT()

    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.05, steps=3)

    forces = atoms.get_forces()
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))

    is_min_below = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=max_force * 0.9,
        check_hessian=False,
    )
    assert is_min_below is False

    is_min_above = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=max_force * 1.1,
        check_hessian=False,
    )
    assert is_min_above is True


def test_is_true_minimum_passes_explicit_vibration_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SCGO derives Vibrations indices from FixAtoms and passes them explicitly."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    atoms.calc = EMT()
    atoms.set_constraint(FixAtoms(indices=[0]))  # freeze atom 0
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.01, steps=10)

    MockVibrationsCapture.last_indices = None
    MockVibrationsCapture.call_count = 0
    monkeypatch.setattr("scgo.utils.helpers.Vibrations", MockVibrationsCapture)

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )
    assert is_min is True
    assert list(MockVibrationsCapture.last_indices) == [1]
    assert MockVibrationsCapture.call_count == 1


def test_is_true_minimum_unconstrained_full_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without FixAtoms, every atom is displaced (full range indices)."""
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2.0], [0, 0, 4.0]])
    atoms.calc = EMT()
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.05, steps=10)

    MockVibrationsCapture.last_indices = None
    monkeypatch.setattr("scgo.utils.helpers.Vibrations", MockVibrationsCapture)

    is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )
    assert list(MockVibrationsCapture.last_indices) == [0, 1, 2]


def test_is_true_minimum_all_fixed_skips_hessian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When every atom is fixed, the Hessian check is skipped (no Vibrations call)."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.0]])
    atoms.calc = EMT()
    atoms.set_constraint(FixAtoms(indices=[0, 1]))

    MockVibrationsCapture.call_count = 0
    monkeypatch.setattr("scgo.utils.helpers.Vibrations", MockVibrationsCapture)

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )
    assert is_min is True
    assert MockVibrationsCapture.call_count == 0


def test_is_true_minimum_no_moments_of_inertia_for_periodic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Periodic / constrained checks log zero modes as 0, skipping inertia calc."""
    atoms = Atoms(
        "Pt2",
        positions=[[0, 0, 0], [0, 0, 2.0]],
        cell=[10, 10, 10],
        pbc=True,
    )
    atoms.calc = EMT()
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.05, steps=10)

    moi_calls = {"n": 0}

    def _moi(self: Atoms, **_kwargs: Any) -> np.ndarray:
        moi_calls["n"] += 1
        return np.array([1.0, 1.0, 1.0])

    monkeypatch.setattr(type(atoms), "get_moments_of_inertia", _moi)
    monkeypatch.setattr("scgo.utils.helpers.Vibrations", MockVibrationsCapture)

    is_min = is_true_minimum(
        atoms,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold=50.0,
    )
    assert is_min is True
    assert moi_calls["n"] == 0


def test_is_true_minimum_rejects_empty_atoms() -> None:
    assert is_true_minimum(Atoms(), calculator=EMT(), check_hessian=False) is False


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_is_true_minimum_rejects_non_finite_forces(bad_val: float) -> None:
    class _BadForceCalc:
        def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
            return np.array([[bad_val, 0.0, 0.0]])

    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    bad_calc: Any = _BadForceCalc()
    assert is_true_minimum(atoms, calculator=bad_calc, check_hessian=False) is False


@pytest.mark.parametrize(
    "bad_freqs",
    [
        np.array([float("nan"), 10.0, 20.0]),
        np.array([float("inf"), 10.0, 20.0]),
        np.array([complex(float("nan"), 0.0), 10.0 + 0j]),
    ],
)
def test_is_true_minimum_rejects_non_finite_frequencies(
    monkeypatch: pytest.MonkeyPatch, bad_freqs: np.ndarray
) -> None:
    class _BadFreqVib:
        def __init__(
            self,
            atoms: Atoms,
            name: str | None = None,
            indices: list[int] | None = None,
        ) -> None:
            pass

        def run(self) -> None:
            pass

        def get_frequencies(self) -> np.ndarray:
            return bad_freqs

        def clean(self) -> None:
            pass

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.01, steps=20)
    monkeypatch.setattr("scgo.utils.helpers.Vibrations", _BadFreqVib)

    assert is_true_minimum(atoms, calculator=EMT(), check_hessian=True) is False


def test_is_true_minimum_prefers_analytical_get_hessian_and_mass_scales_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calculators exposing get_hessian bypass Vibrations; auto cutoff scales with mass."""
    ch4 = Atoms(
        "CH4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]]
    )
    pt2 = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    assert resolve_imag_freq_threshold("auto", atoms=ch4) == pytest.approx(50.0)
    pt_cut = resolve_imag_freq_threshold("auto", atoms=pt2)
    assert 15.0 <= pt_cut <= 17.5

    class _FailIfCalledVib:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "Vibrations must not run when get_hessian is available"
            )

    monkeypatch.setattr("scgo.utils.helpers.Vibrations", _FailIfCalledVib)

    class _AnalyticalCalc:
        def __init__(self, eigval_ev_per_ang2: float) -> None:
            self._k = eigval_ev_per_ang2

        def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
            return np.zeros((2, 3), dtype=float)

        def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
            h = np.eye(6, dtype=float) * abs(self._k)
            h[0, 0] = self._k
            return h

    pos_calc: Any = _AnalyticalCalc(2.0)
    assert (
        is_true_minimum(
            pt2,
            calculator=pos_calc,
            check_hessian=True,
            imag_freq_threshold="auto",
        )
        is True
    )
    soft_saddle_calc: Any = _AnalyticalCalc(-0.35)
    assert (
        is_true_minimum(
            pt2,
            calculator=soft_saddle_calc,
            check_hessian=True,
            imag_freq_threshold=50.0,
        )
        is True
    )
    assert (
        is_true_minimum(
            pt2,
            calculator=soft_saddle_calc,
            check_hessian=True,
            imag_freq_threshold="auto",
        )
        is False
    )


@pytest.mark.requires_multicore
@pytest.mark.xdist_group(name="no_nested_pool")
def test_is_true_minimum_parallel_matches_serial_and_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent calls across ProcessPoolExecutor workers stay isolated and leave no files."""
    import tempfile

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(_vib_leftovers())

    serial = [_check_case(case) for case in CASES]

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        parallel = list(executor.map(_check_case, CASES))

    assert parallel == serial
    assert parallel == [case[2] for case in CASES]

    after = set(_vib_leftovers())
    assert after == before, f"leftover vibration cache files: {sorted(after - before)}"


def test_is_true_minimum_repeated_calls_are_independent() -> None:
    """Sequential calls reusing the same process do not share a vibration cache."""
    first = _check_case(("Pt", 2.6, True))
    second = _check_case(("Pt", 1.2, False))
    third = _check_case(("Pt", 2.6, True))

    assert (first, second, third) == (True, False, True)
