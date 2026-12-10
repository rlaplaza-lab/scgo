"""Shared distance, rotation, and degenerate-axis helpers."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import get_rotation_matrix

from scgo.initialization.geometry_helpers import _unit_vector
from scgo.utils.geometry_math import (
    DEGENERATE_AXIS,
    ROTATION_AXIS_TOLERANCE,
    append_unique_unit_vector,
    normalize_or,
    pairwise_distances,
    random_unit_vector,
    rotation_matrix_axis_angle,
)


class _Zeros:
    def standard_normal(self, _n):
        return np.zeros(3)


class _Fixed:
    def __init__(self, value):
        self._value = np.asarray(value, dtype=float)

    def standard_normal(self, _n):
        return self._value.copy()


def test_normalize_or_degenerate_axis_and_unit_vector_band():
    assert np.allclose(normalize_or(np.zeros(3)), DEGENERATE_AXIS)
    # Between the default 1e-12 floor and the initialization 1e-10 floor.
    small = np.array([5e-11, 0.0, 0.0])
    assert np.allclose(normalize_or(small), [1.0, 0.0, 0.0])
    assert np.allclose(_unit_vector(small), DEGENERATE_AXIS)
    assert pytest.approx(1e-10) == ROTATION_AXIS_TOLERANCE


def test_random_unit_vector_and_append_unique_unit_vector():
    zeros = _Zeros()
    assert np.allclose(random_unit_vector(zeros), DEGENERATE_AXIS)
    direction = np.array([3.0, 0.0, 0.0])
    assert np.allclose(random_unit_vector(_Fixed(direction)), [1.0, 0.0, 0.0])

    candidates: list[np.ndarray] = []
    append_unique_unit_vector(candidates, np.zeros(3))
    assert candidates == []
    append_unique_unit_vector(candidates, [2.0, 0.0, 0.0])
    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0], [1.0, 0.0, 0.0])
    # Nearly parallel vector is skipped; orthogonal vector is appended.
    append_unique_unit_vector(candidates, [1.0, 1e-4, 0.0])
    assert len(candidates) == 1
    append_unique_unit_vector(candidates, [0.0, 5.0, 0.0])
    assert len(candidates) == 2
    np.testing.assert_allclose(candidates[1], [0.0, 1.0, 0.0])


def test_rotation_matches_ase_and_identity_below_tolerance():
    axis = np.array([0.0, 0.0, 2.0])
    angle = 0.4
    got = rotation_matrix_axis_angle(axis, angle)
    expected = get_rotation_matrix(axis / np.linalg.norm(axis), angle)
    assert np.allclose(got, expected)
    assert np.allclose(
        rotation_matrix_axis_angle(np.array([1e-11, 0.0, 0.0]), angle), np.eye(3)
    )


def test_pairwise_distances_mic_policy():
    left = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    cell = np.eye(3) * 10.0
    pbc = np.array([True, True, True])
    mic = pairwise_distances(left, cell=cell, pbc=pbc, use_mic=True)
    atoms = Atoms("H2", positions=left, cell=cell, pbc=pbc)
    assert np.allclose(mic, atoms.get_all_distances(mic=True))

    no_pbc = np.array([False, False, False])
    cartesian = pairwise_distances(
        left, cell=cell, pbc=no_pbc, use_mic=True, require_any_pbc=True
    )
    assert np.allclose(cartesian[0, 1], 9.0)
    # Without the prefilter guard, use_mic still calls ASE even if pbc is false.
    forced = pairwise_distances(left, cell=cell, pbc=no_pbc, use_mic=True)
    assert forced.shape == (2, 2)


def test_rotation_matrix_a_to_b_general_parallel_antiparallel_and_zero():
    from scgo.utils.geometry_math import rotation_matrix_a_to_b

    # General pair
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([-2.0, 1.0, 0.5])
    r = rotation_matrix_a_to_b(a, b)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert pytest.approx(1.0) == float(np.linalg.det(r))
    assert np.allclose(r @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-12)

    # Parallel -> identity
    assert np.allclose(rotation_matrix_a_to_b(a, 5.0 * a), np.eye(3), atol=1e-12)

    # Antiparallel (180 degrees) including along x-axis
    for vec in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        r180 = rotation_matrix_a_to_b(vec, -vec)
        assert np.allclose(r180.T @ r180, np.eye(3), atol=1e-12)
        assert pytest.approx(1.0) == float(np.linalg.det(r180))
        assert np.allclose(r180 @ vec, -vec, atol=1e-12)

    # Zero vector -> identity
    assert np.allclose(rotation_matrix_a_to_b(np.zeros(3), b), np.eye(3))


def test_random_rotation_matrix_is_proper_orthogonal():
    from scgo.utils.geometry_math import random_rotation_matrix

    rng = np.random.default_rng(42)
    for _ in range(10):
        r = random_rotation_matrix(rng)
        assert r.shape == (3, 3)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert pytest.approx(1.0, abs=1e-12) == float(np.linalg.det(r))


def test_kabsch_rotation_in_plane_aligns_and_fixes_normal_axis():
    from scgo.exceptions import SCGOValidationError
    from scgo.utils.geometry_math import kabsch_rotation_in_plane

    ref = np.array([[1.0, 0.0, 2.0], [0.0, 2.0, 5.0], [-1.0, 1.0, -3.0]])
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    r_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    moving = ref @ r_z.T
    recovered = kabsch_rotation_in_plane(ref, moving, surface_normal_axis=2)
    assert np.allclose(moving @ recovered.T, ref, atol=1e-10)
    assert np.allclose(recovered[:, 2], [0.0, 0.0, 1.0])
    assert np.allclose(recovered[2, :], [0.0, 0.0, 1.0])

    with pytest.raises(
        SCGOValidationError, match="surface_normal_axis must be 0, 1, or 2"
    ):
        kabsch_rotation_in_plane(ref, moving, surface_normal_axis=3)


def test_combine_atoms_top_layer_indices_and_concatenate():
    from scgo.utils.combine_atoms import (
        concatenate_inherit_cell_pbc,
        top_layer_indices,
    )

    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 3.0], [0.0, 0.0, 4.0]])
    assert top_layer_indices(pos, 2, thickness=1.5) == [1, 3]
    assert top_layer_indices(pos, 2, thickness=0.0) == [1]
    assert top_layer_indices(pos, 2, thickness=-1.0) == []
    assert top_layer_indices(pos, 2, thickness=float("nan")) == []
    assert top_layer_indices(np.empty((0, 3)), 2, thickness=2.0) == []

    pos_nan = pos.copy()
    pos_nan[0, 2] = float("nan")
    assert top_layer_indices(pos_nan, 2, thickness=2.0) == []

    base = Atoms(
        "Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=[True, True, False]
    )
    mobile = Atoms("O", positions=[[1, 1, 2]], cell=[4, 4, 4], pbc=False)
    combined = concatenate_inherit_cell_pbc(base, mobile)
    assert len(combined) == 2
    assert np.allclose(combined.cell.array, base.cell.array)
    assert list(combined.pbc) == [True, True, False]
    # Mutating combined does not mutate base or mobile.
    combined.positions[1, 0] = 99.0
    assert mobile.positions[0, 0] == pytest.approx(1.0)
