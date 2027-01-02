"""Block-aware, component-weighted uniqueness comparator tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from scgo.constants import DEFAULT_COMPARATOR_TOL, DEFAULT_PAIR_COR_MAX
from scgo.exceptions import SCGOValidationError
from scgo.utils.comparators import (
    ComparatorBlock,
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    get_block_distance_units,
)


def _blocks_for(n_slab: int, n_ads: int, *, n_support: int = 0) -> ComparatorBlocks:
    ranges: list[tuple[str, int, int]] = []
    if n_support:
        ranges.append(("mobile_slab", 0, n_support))
    if n_ads:
        ranges.append(("adsorbate", n_slab, n_slab + n_ads))
    return ComparatorBlocks.from_ranges(ranges)


# --- Validation ---------------------------------------------------------------


def test_invalid_role_rejected() -> None:
    with pytest.raises(SCGOValidationError, match="Unknown comparator block role"):
        ComparatorBlock(role="mantle", indices=(0, 1))


def test_non_monotonic_indices_rejected() -> None:
    with pytest.raises(SCGOValidationError, match="strictly increasing"):
        ComparatorBlock(role="deposit", indices=(2, 1))


def test_overlapping_blocks_rejected() -> None:
    with pytest.raises(SCGOValidationError, match="overlap"):
        ComparatorBlocks(
            blocks=(
                ComparatorBlock(role="deposit", indices=(0, 1, 2)),
                ComparatorBlock(role="adsorbate", indices=(2, 3)),
            )
        )


def test_weights_require_blocks() -> None:
    with pytest.raises(SCGOValidationError, match="requires blocks"):
        PureInteratomicDistanceComparator(component_weights={"deposit": 0.5})


def test_unknown_weight_role_rejected_at_comparator() -> None:
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 2)])
    with pytest.raises(SCGOValidationError, match="not among the provided blocks"):
        PureInteratomicDistanceComparator(
            blocks=blocks,
            component_weights={"adsorbate": 0.5},
        )


def test_negative_weight_rejected_at_comparator() -> None:
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 2)])
    with pytest.raises(SCGOValidationError, match="non-negative"):
        PureInteratomicDistanceComparator(
            blocks=blocks, component_weights={"deposit": -0.5}
        )


def test_boolean_weight_rejected_at_comparator() -> None:
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 2)])
    with pytest.raises(SCGOValidationError, match="weight|bool|numeric"):
        PureInteratomicDistanceComparator(
            blocks=blocks,
            component_weights={"deposit": True},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize("bad_cross", [-0.1, float("nan"), float("inf")])
def test_invalid_cross_weight_rejected(bad_cross: float) -> None:
    from scgo.utils.comparators import uniqueness_settings_from_mapping

    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 2)])
    with pytest.raises(SCGOValidationError, match="non-negative finite"):
        PureInteratomicDistanceComparator(blocks=blocks, cross_weight=bad_cross)
    with pytest.raises(SCGOValidationError, match="non-negative finite"):
        uniqueness_settings_from_mapping({"comparator_cross_weight": bad_cross})


def test_block_indices_out_of_range_rejected_at_compare_time() -> None:
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 5)])
    comparator = PureInteratomicDistanceComparator(blocks=blocks)
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(SCGOValidationError, match="out of range"):
        comparator.get_differences(atoms, atoms.copy())


# --- Single-block equivalence with the legacy window --------------------------


def test_single_block_matches_legacy_math() -> None:
    rng = np.random.default_rng(7)
    pos = rng.uniform(0, 5, (6, 3))
    a1 = Atoms("Pt6", positions=pos)
    pos2 = pos + rng.normal(0, 0.05, pos.shape)
    a2 = Atoms("Pt6", positions=pos2)

    legacy = PureInteratomicDistanceComparator(n_top=6)
    single_block = PureInteratomicDistanceComparator(
        n_top=6, blocks=ComparatorBlocks.from_ranges([("deposit", 0, 6)])
    )
    assert legacy.get_differences(a1, a2) == pytest.approx(
        single_block.get_differences(a1, a2)
    )


# --- Cross-block pairs expose binding geometry --------------------------------


def test_cross_pairs_separate_binding_sites_legacy_cannot() -> None:
    """A monatomic adsorbate has no intra-element pairs; only cross terms can
    distinguish its registry on the surface."""
    slab = fcc111("Pt", size=(2, 4, 1), vacuum=8.0, orthogonal=True)
    n_slab = len(slab)
    top = slab.positions[:, 2].max()
    # Two inequivalent hollow sites ~1.4 A apart in-plane.
    site_a = [slab.positions[0, 0] + 1.42, slab.positions[0, 1], top + 1.3]
    site_b = [slab.positions[0, 0] + 2.84, slab.positions[0, 1], top + 1.3]
    a1 = slab.copy() + Atoms("O", positions=[site_a])
    a2 = slab.copy() + Atoms("O", positions=[site_b])
    for atoms in (a1, a2):
        atoms.cell = slab.cell
        atoms.pbc = slab.pbc

    legacy = PureInteratomicDistanceComparator(n_top=1)  # window = O alone
    cum_l, max_l = legacy.get_differences(a1[[-1]], a2[[-1]])
    assert max_l == pytest.approx(0.0)

    blocky = PureInteratomicDistanceComparator(
        n_top=len(a1),
        mic=True,
        blocks=_blocks_for(n_slab=n_slab, n_ads=1, n_support=n_slab),
    )
    _cum, max_diff = blocky.get_differences(a1, a2)
    assert max_diff > 0.3
    assert not blocky.looks_like(a1, a2)


# --- Dilution: same-element support swamps the deposit in one shared bucket ---


def _pt_support_plus_tetramer(
    slab_top_noise: np.ndarray | None,
    tetramer_shift: float,
) -> tuple[Atoms, Atoms]:
    """A two-layer Pt support + Pt4 deposit; all atoms share one element.

    Layout: [9 support Pt][4 deposit Pt], mimicking a Pt cluster on a Pt slab
    whose top layers only relax.
    """
    # Bottom 9 atoms on a flat lattice; deposit as a relaxed tetramer above.
    base = [
        [0, 0, 0],
        [2.8, 0, 0],
        [0, 2.8, 0],
        [2.8, 2.8, 0],
        [1.4, 1.4, 0],
        [2.8, 0, 2.8],
        [0, 2.8, 2.8],
        [2.8, 2.8, 2.8],
        [1.4, 1.4, 2.8],
    ]
    tetra = [[1.4, 1.4, 4.6], [3.4, 1.4, 5.4], [1.4, 3.4, 5.4], [2.4, 2.4, 6.4]]
    pos_a = np.array(base + tetra, dtype=float)
    pos_b = pos_a.copy()
    if slab_top_noise is not None:
        pos_a[:9] += slab_top_noise
        pos_b[:9] += slab_top_noise
    pos_b[-1] += np.array([tetramer_shift, 0.0, 0.0])
    a = Atoms("Pt13", positions=pos_a)
    b = Atoms("Pt13", positions=pos_b)
    return a, b


def test_block_aware_separates_deposit_legacy_merges() -> None:
    """The motivating case: a globally optimized deposit on a barely-moving
    same-element support. One shared-bucket window merges distinct deposits;
    role blocks do not."""
    noise = np.random.default_rng(5).normal(0, 0.02, (9, 3))
    a, b = _pt_support_plus_tetramer(noise, tetramer_shift=0.5)

    blocks = ComparatorBlocks.from_ranges([("mobile_slab", 0, 9), ("deposit", 9, 13)])
    legacy = PureInteratomicDistanceComparator(n_top=13)  # single shared bucket
    cum_l, max_l = legacy.get_differences(a, b)
    assert cum_l < DEFAULT_COMPARATOR_TOL
    assert max_l < DEFAULT_PAIR_COR_MAX

    blocky = PureInteratomicDistanceComparator(n_top=13, blocks=blocks)
    cum_b, _max_b = blocky.get_differences(a, b)
    # The same differences read far larger once the deposit normalizes alone.
    assert not blocky.looks_like(a, b)
    assert cum_b > cum_l


def test_mobile_slab_weight_controls_reconstruction_sensitivity() -> None:
    """Support-only differences count at weight 1.0 and vanish at weight 0."""
    rng = np.random.default_rng(8)
    deposit = rng.uniform(0, 5, (4, 3)) + np.array([0.0, 0.0, 10.0])
    support_a = rng.uniform(0, 8, (9, 3))
    support_b = support_a + np.random.default_rng(9).normal(0, 0.25, (9, 3))

    x = Atoms("Pt13", positions=np.vstack([support_a, deposit]))
    y = Atoms("Pt13", positions=np.vstack([support_b, deposit]))

    blocks = ComparatorBlocks.from_ranges([("mobile_slab", 0, 9), ("deposit", 9, 13)])
    full_w = PureInteratomicDistanceComparator(n_top=13, blocks=blocks)
    zero_w = PureInteratomicDistanceComparator(
        n_top=13, blocks=blocks, component_weights={"mobile_slab": 0.0}
    )

    cum_full, _ = full_w.get_differences(x, y)
    cum_zero, max_zero = zero_w.get_differences(x, y)
    assert full_w.looks_like(x, y) is False
    assert cum_zero == pytest.approx(0.0)
    assert max_zero == pytest.approx(0.0)
    assert cum_full > DEFAULT_COMPARATOR_TOL


# --- Composition / cache behavior ---------------------------------------------


def test_per_block_composition_mismatch_returns_inf() -> None:
    a1 = Atoms("Pt2O", positions=[[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]])
    a2 = Atoms("PtO2", positions=[[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]])
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 2), ("adsorbate", 2, 3)])
    comparator = PureInteratomicDistanceComparator(blocks=blocks)
    cum, mx = comparator.get_differences(a1, a2)
    assert math.isinf(cum) and math.isinf(mx)


def test_block_fingerprint_cache_isolation_and_invalidation() -> None:
    from scgo.utils.comparators import _get_sorted_dist_cache_store

    atoms = Atoms(
        "Pt3O", positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [0.75, 0.75, 2.0]]
    )
    b_small = ComparatorBlocks.from_ranges([("deposit", 0, 3)])
    u1 = get_block_distance_units(atoms, mic=False, blocks=b_small)
    assert set(u1.keys()) == {("intra", 0, 78, 78)}

    b_split = ComparatorBlocks.from_ranges([("deposit", 0, 3), ("adsorbate", 3, 4)])
    u2 = get_block_distance_units(atoms, mic=False, blocks=b_split)
    assert ("cross", 0, 1, 78, 8) in u2
    # Both block signatures must remain cached and return the cached object directly.
    store = _get_sorted_dist_cache_store(atoms)
    assert len(store) >= 2
    u1_again = get_block_distance_units(atoms, mic=False, blocks=b_small)
    assert u1_again is u1

    pos = atoms.get_positions()
    pos[0, 0] += 0.2
    atoms.set_positions(pos)
    u1_new = get_block_distance_units(atoms, mic=False, blocks=b_small)
    assert u1_new is not u1
    assert not np.allclose(u1_new[("intra", 0, 78, 78)], u1[("intra", 0, 78, 78)])


def test_blocks_signature_stable_and_distinct() -> None:
    a = ComparatorBlocks.from_ranges([("deposit", 0, 3), ("adsorbate", 3, 4)])
    b = ComparatorBlocks.from_ranges([("deposit", 0, 3), ("adsorbate", 3, 4)])
    c = ComparatorBlocks.from_ranges([("adsorbate", 3, 4), ("deposit", 0, 3)])
    assert a.signature() == b.signature()
    assert a.signature() != c.signature()


def test_heteronuclear_intra_block_pairs_distinguish_bond_lengths() -> None:
    """Heteronuclear intra-block pairs produce ('intra', bi, z1, z2) units and detect bond changes."""
    # Single CO adsorbate block: no homonuclear pairs at all, only (6, 8).
    co_short = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    co_long = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.55]])
    co_blocks = ComparatorBlocks.from_ranges([("adsorbate", 0, 2)])
    units_short = get_block_distance_units(co_short, mic=False, blocks=co_blocks)
    assert set(units_short.keys()) == {("intra", 0, 6, 8)}
    assert units_short[("intra", 0, 6, 8)] == pytest.approx([1.15])

    co_comp = PureInteratomicDistanceComparator(blocks=co_blocks)
    cum, mx = co_comp.get_differences(co_short, co_long)
    assert mx == pytest.approx(0.40)
    assert cum > 0.2
    assert co_comp.looks_like(co_short, co_long) is False

    # Alloy Au2Pt2 deposit block on a Pt support: intra-block Au-Pt (78, 79) unit distinguishes swap/stretch.
    alloy_a = Atoms(
        "Pt2Au2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 2.6, 0.0],
            [2.6, 2.6, 0.0],
        ],
    )
    alloy_b = alloy_a.copy()
    alloy_b.positions[2:] += np.array(
        [0.0, 0.8, 0.0]
    )  # preserves Pt-Pt and Au-Au, stretches Au-Pt
    alloy_blocks = ComparatorBlocks.from_ranges([("deposit", 0, 4)])
    alloy_units = get_block_distance_units(alloy_a, mic=False, blocks=alloy_blocks)
    assert {("intra", 0, 78, 78), ("intra", 0, 78, 79), ("intra", 0, 79, 79)} == set(
        alloy_units.keys()
    )
    alloy_comp = PureInteratomicDistanceComparator(blocks=alloy_blocks)
    assert alloy_comp.looks_like(alloy_a, alloy_b) is False


def test_block_weights_must_retain_at_least_one_weighted_distance_pair() -> None:
    """Zeroing weights so no intra or cross pair remains must raise instead of returning (0, 0)."""
    from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
    from scgo.utils.comparators import UniquenessSettings

    # Single-atom adsorbate + 3-atom deposit: zeroing deposit leaves 0 intra pairs and 0 cross pairs.
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, 3), ("adsorbate", 3, 4)])
    with pytest.raises(SCGOValidationError, match="zero weighted distance pairs"):
        PureInteratomicDistanceComparator(
            blocks=blocks, component_weights={"deposit": 0.0, "adsorbate": 1.0}
        )
    with pytest.raises(SCGOValidationError, match="zero weighted distance pairs"):
        PureInteratomicDistanceComparator(
            blocks=blocks, component_weights={"deposit": 0.0, "adsorbate": 0.0}
        )
    # Two 1-atom blocks with cross_weight=0 also have zero weighted pairs.
    two_single = ComparatorBlocks.from_ranges([("deposit", 0, 1), ("adsorbate", 1, 2)])
    with pytest.raises(SCGOValidationError, match="zero weighted distance pairs"):
        PureInteratomicDistanceComparator(blocks=two_single, cross_weight=0.0)
    # Positive cross_weight across two 1-atom blocks IS valid.
    assert PureInteratomicDistanceComparator(blocks=two_single, cross_weight=0.5)

    # Guard also fires in resolve_uniqueness_geometry.
    with pytest.raises(SCGOValidationError, match="zero weighted distance pairs"):
        resolve_uniqueness_geometry(
            system_type="gas_cluster_adsorbate",
            n_atoms=4,
            counts=(3, 1),
            settings=UniquenessSettings(
                component_weights={"deposit": 0.0, "adsorbate": 1.0}
            ),
        )


def test_filter_unique_minima_blocks_only_and_single_zero_weight_block() -> None:
    """filter_unique_minima accepts blocks without n_top; 1-atom zero-weight block fails."""
    from scgo.utils.helpers import filter_unique_minima

    a1 = Atoms("Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]])
    a2 = Atoms("Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 2.5]])
    blocks = ComparatorBlocks(
        blocks=(
            ComparatorBlock(role="mobile_slab", indices=(0, 1)),
            ComparatorBlock(role="deposit", indices=(2, 3)),
        )
    )
    unique = filter_unique_minima(
        [(0.0, a1), (0.01, a2)],
        energy_tolerance=0.1,
        blocks=blocks,
        component_weights={"mobile_slab": 0.0, "deposit": 1.0},
        cross_weight=1.0,
    )
    assert len(unique) == 2

    single_block = ComparatorBlocks(
        blocks=(ComparatorBlock(role="deposit", indices=(0,)),)
    )
    with pytest.raises(SCGOValidationError, match="weight > 0"):
        PureInteratomicDistanceComparator(
            n_top=None, blocks=single_block, component_weights={"deposit": 0.0}
        )
