"""Unit tests covering the full public API of ``scgo.surface.layers``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from scgo.exceptions import SCGOValidationError
from scgo.surface import layers as layers_mod
from scgo.surface.layers import (
    clear_exposed_top_layer_cache,
    detect_slab_layer_count,
    effective_layer_cluster_threshold,
    resolve_layer_cluster_threshold,
    resolve_slab_mobile_or_fixed_indices,
    slab_exposed_top_layer_indices,
    support_registry_layer_indices,
    top_slab_layer_indices,
    validate_slab_layer_count_bounds,
    validate_slab_layer_policy,
)


def _rotated_slab(axis: int) -> Atoms:
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    if axis == 2:
        return slab
    # axis=0 puts old z (2) in col 0; axis=1 puts old z (2) in col 1.
    perm = [2, 0, 1] if axis == 0 else [1, 2, 0]
    out = slab.copy()
    out.set_cell(np.asarray(slab.cell)[np.ix_(perm, perm)], scale_atoms=False)
    out.set_positions(slab.positions[:, perm])
    out.set_pbc(tuple(bool(slab.pbc[p]) for p in perm))
    return out


def test_layers_all_matches_public_functions() -> None:
    expected = {
        "clear_exposed_top_layer_cache",
        "detect_slab_layer_count",
        "effective_layer_cluster_threshold",
        "resolve_layer_cluster_threshold",
        "resolve_slab_mobile_or_fixed_indices",
        "slab_exposed_top_layer_indices",
        "support_registry_layer_indices",
        "top_slab_layer_indices",
        "validate_slab_layer_count_bounds",
        "validate_slab_layer_policy",
    }
    assert set(layers_mod.__all__) == expected


def test_resolve_and_effective_layer_cluster_threshold() -> None:
    assert resolve_layer_cluster_threshold(None) is None
    assert resolve_layer_cluster_threshold("auto") is None
    assert resolve_layer_cluster_threshold(1.25) == pytest.approx(1.25)
    with pytest.raises(SCGOValidationError):
        resolve_layer_cluster_threshold(-0.5)
    with pytest.raises(SCGOValidationError):
        resolve_layer_cluster_threshold("bad")

    assert effective_layer_cluster_threshold("auto", 0.9) == pytest.approx(0.9)
    assert effective_layer_cluster_threshold(None, 0.9) == pytest.approx(0.9)
    assert effective_layer_cluster_threshold(1.4, 0.9) == pytest.approx(1.4)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_layer_detection_and_mobile_fixed_partition_across_axes(axis: int) -> None:
    slab = _rotated_slab(axis)
    pos = slab.get_positions()
    assert detect_slab_layer_count(pos, axis) == 3
    validate_slab_layer_count_bounds(
        3, n_fix_bottom_slab_layers=1, n_relax_top_slab_layers=1
    )
    with pytest.raises(SCGOValidationError):
        validate_slab_layer_count_bounds(3, n_fix_bottom_slab_layers=3)
    with pytest.raises(SCGOValidationError):
        validate_slab_layer_count_bounds(3, n_relax_top_slab_layers=3)

    top_idx = top_slab_layer_indices(pos, axis)
    exposed_idx = slab_exposed_top_layer_indices(slab, axis)
    assert len(top_idx) == 4
    assert sorted(exposed_idx) == sorted(top_idx)

    fixed, mobile = resolve_slab_mobile_or_fixed_indices(
        pos, axis, n_fix_bottom_slab_layers=2
    )
    assert len(fixed) == 8 and len(mobile) == 4
    assert fixed.isdisjoint(mobile)
    assert fixed | mobile == set(range(len(slab)))

    fixed2, mobile2 = resolve_slab_mobile_or_fixed_indices(
        pos, axis, n_relax_top_slab_layers=1
    )
    assert fixed2 == fixed and mobile2 == mobile

    reg = support_registry_layer_indices(
        pos,
        axis,
        fix_all_slab_atoms=True,
        n_relax_top_slab_layers=None,
        n_fix_bottom_slab_layers=None,
    )
    assert len(reg) == 8


def test_validate_slab_layer_policy_and_cache_clear() -> None:
    validate_slab_layer_policy(
        fix_all_slab_atoms=True,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=None,
    )
    with pytest.raises(SCGOValidationError):
        validate_slab_layer_policy(
            fix_all_slab_atoms=True,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=None,
        )
    with pytest.raises(SCGOValidationError):
        validate_slab_layer_policy(
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=1,
        )

    slab = _rotated_slab(2)
    idx1 = slab_exposed_top_layer_indices(slab, 2)
    clear_exposed_top_layer_cache()
    idx2 = slab_exposed_top_layer_indices(slab, 2)
    assert idx1 == idx2
