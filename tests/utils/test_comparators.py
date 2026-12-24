"""Structure and energy-structure comparator and fingerprint tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_PAIR_COR_MAX,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_TS_PAIR_COR_BOND_FRACTION,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import resolve_neb_mic, resolve_structure_mic
from scgo.utils.comparators import (
    _SORTED_DIST_FP_ATTR_KEY,
    ComparatorBlocks,
    EnergyAndStructureComparator,
    PureInteratomicDistanceComparator,
    _compute_block_distance_units,
    _compute_sorted_dist_list,
    _sorted_dist_cache_slot,
    create_geometry_comparator,
    get_block_distance_units,
    get_sorted_dist_list,
    resolve_pair_cor_max,
    uniqueness_settings_from_mapping,
)
from scgo.utils.diversity_scorer import DiversityScorer

POSITIONS = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.1, 0.0]]


# --- MIC flag behavior -------------------------------------------------------


def test_pure_comparator_mic_false_does_not_fold_under_pbc() -> None:
    """Periodic near-images must differ when mic=False and match when mic=True."""
    cell = [8.0, 8.0, 12.0]
    a1 = Atoms(
        "Pt2",
        positions=[[0.10, 0.0, 0.0], [7.90, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    a2 = Atoms(
        "Pt2",
        positions=[[0.10, 0.0, 0.0], [-0.10, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    no_mic = PureInteratomicDistanceComparator(n_top=2, mic=False)
    with_mic = PureInteratomicDistanceComparator(n_top=2, mic=True)
    assert bool(no_mic.looks_like(a1, a2)) is False
    assert bool(with_mic.looks_like(a1, a2)) is True

    fp_no = get_sorted_dist_list(a1, mic=False)
    fp_yes = get_sorted_dist_list(a1, mic=True)
    # Without MIC the long in-cell Pt–Pt distance remains ~7.8 Å.
    assert float(fp_no[(78, 78)][0]) > 7.0
    assert float(fp_yes[(78, 78)][0]) < 1.0


def test_resolve_structure_mic_gas_vs_surface() -> None:
    assert resolve_structure_mic("gas_cluster") is False
    assert resolve_structure_mic("gas_cluster_adsorbate") is False
    assert resolve_neb_mic("gas_cluster") is False
    assert resolve_neb_mic("gas_cluster_adsorbate") is False

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    cfg_on = SurfaceSystemConfig(slab=slab)
    assert cfg_on.comparator_use_mic is True
    assert resolve_structure_mic("surface_cluster", cfg_on) is True
    assert resolve_neb_mic("surface_cluster") is True
    assert resolve_neb_mic("surface_cluster_adsorbate") is True

    cfg_off = SurfaceSystemConfig(slab=slab, comparator_use_mic=False)
    assert resolve_structure_mic("surface_cluster", cfg_off) is False


# --- Composition mismatch handling -------------------------------------------


def test_looks_like_false_for_same_elements_different_counts() -> None:
    """Au2Pt vs AuPt2: same element set, different counts -> not similar."""
    a1 = Atoms("Au2Pt", positions=POSITIONS)
    a2 = Atoms("AuPt2", positions=POSITIONS)
    comp = PureInteratomicDistanceComparator()

    assert comp.looks_like(a1, a2) is False

    cum_diff, max_diff = comp.get_differences(a1, a2)
    assert math.isinf(cum_diff)
    assert math.isinf(max_diff)


def test_looks_like_false_for_disjoint_elements() -> None:
    """Pt3 vs Au3 (disjoint elements) returns False instead of raising."""
    a1 = Atoms("Pt3", positions=POSITIONS)
    a2 = Atoms("Au3", positions=POSITIONS)
    comp = PureInteratomicDistanceComparator()

    assert comp.looks_like(a1, a2) is False


def test_same_composition_comparison_still_works() -> None:
    """Identical / distinct same-composition structures keep their verdicts."""
    a1 = Atoms("Au2Pt", positions=POSITIONS)
    same = a1.copy()
    different = Atoms(
        "Au2Pt", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.5, 4.3, 0.0]]
    )
    comp = PureInteratomicDistanceComparator()

    assert bool(comp.looks_like(a1, same)) is True
    assert bool(comp.looks_like(a1, different)) is False


def test_ga_style_population_dedup_does_not_crash() -> None:
    """GA-style looks_like over a mixed-composition pool must not raise."""
    pool = [
        Atoms("Au2Pt", positions=POSITIONS),
        Atoms("AuPt2", positions=POSITIONS),
        Atoms("Pt3", positions=POSITIONS),
        Atoms("Au2Pt", positions=POSITIONS),
    ]
    for i, atoms in enumerate(pool):
        atoms.info["confid"] = i

    comp = PureInteratomicDistanceComparator()

    def _count_matches(a: Atoms) -> int:
        n = 0
        for b in pool:
            if a.info.get("confid") == b.info.get("confid"):
                continue
            if comp.looks_like(a, b):
                n += 1
        return n

    counts = [_count_matches(a) for a in pool]

    # Only the two identical Au2Pt entries match each other.
    assert counts == [1, 0, 0, 1]


def test_diversity_scorer_handles_mixed_compositions() -> None:
    """Diversity scoring over mixed compositions stays finite and non-negative."""
    comp = PureInteratomicDistanceComparator()
    scorer = DiversityScorer(
        [Atoms("Au2Pt", positions=POSITIONS), Atoms("AuPt2", positions=POSITIONS)],
        comp,
    )

    score = scorer.score(Atoms("Pt3", positions=POSITIONS))
    assert math.isfinite(score)
    assert score >= 0.0


# --- Fingerprint helpers -----------------------------------------------------


def test_get_sorted_dist_list() -> None:
    """Test the get_sorted_dist_list function with a simple H2O molecule."""
    atoms = Atoms("H2O", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    dist_dict = get_sorted_dist_list(atoms)
    assert (1, 1) in dist_dict  # H-H
    assert (8, 8) not in dist_dict  # single O has no O-O pair
    assert (1, 8) in dist_dict  # H-O
    assert len(dist_dict[(1, 1)]) == 1  # H-H distance
    assert len(dist_dict[(1, 8)]) == 2  # Two H-O distances
    assert math.isclose(dist_dict[(1, 1)][0], 1.0)
    assert np.allclose(dist_dict[(1, 8)], [1.0, math.sqrt(2.0)])


def test_comparator_identical_structures() -> None:
    """Test that identical structures are recognized as similar."""
    atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    atoms2 = atoms1.copy()
    comp = PureInteratomicDistanceComparator()
    assert comp.looks_like(atoms1, atoms2)


def test_comparator_different_structures() -> None:
    """Test that different structures are recognized as dissimilar."""
    atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    atoms2 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0]])
    comp = PureInteratomicDistanceComparator()
    assert not comp.looks_like(atoms1, atoms2)


def test_comparator_different_composition_returns_false() -> None:
    """Different compositions are not similar (must not raise)."""
    atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    atoms2 = Atoms("Au3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    comp = PureInteratomicDistanceComparator()
    assert comp.looks_like(atoms1, atoms2) is False


def test_comparator_tolerance() -> None:
    """Test that tolerance parameter affects structure comparison."""
    atoms1 = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    atoms2 = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.51]])
    # With default tolerance, they should look alike
    comp_default = PureInteratomicDistanceComparator()
    assert comp_default.looks_like(atoms1, atoms2)

    # With a very small tolerance, they should not look alike
    comp_strict = PureInteratomicDistanceComparator(tol=0.001)
    assert not comp_strict.looks_like(atoms1, atoms2)


def _fp_store(atoms: Atoms, *, n_top: int = 0, mic: bool = False) -> dict[str, Any]:
    """Return the per-window cache entry stored on the Atoms object."""
    store = getattr(atoms, _SORTED_DIST_FP_ATTR_KEY, {})
    n = len(atoms)
    n_top_i = int(n_top)
    if 0 < n_top_i < n:
        start, stop = n - n_top_i, n
    else:
        start, stop = 0, n
    return store.get(
        _sorted_dist_cache_slot(index_start=start, index_stop=stop, mic=mic),
        {},
    )


def test_sorted_dist_list_cache_hit_on_repeated_looks_like() -> None:
    """Repeated looks_like / get_sorted_dist_list should populate and reuse cache."""
    atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.1, 0]])
    atoms2 = atoms1.copy()
    atoms2.positions[2, 1] += 1e-4

    first = get_sorted_dist_list(atoms1)
    assert "_scgo_sorted_dist_fp" not in atoms1.info
    cached_id = id(_fp_store(atoms1)["pair_cor"])
    second = get_sorted_dist_list(atoms1)
    assert second is first
    assert id(second) == cached_id

    comp = PureInteratomicDistanceComparator()
    assert comp.looks_like(atoms1, atoms2)
    assert comp.looks_like(atoms1, atoms2)
    assert "_scgo_sorted_dist_fp" not in atoms1.info
    assert "_scgo_sorted_dist_fp" not in atoms2.info

    # Position change invalidates cache
    atoms1.positions[0, 0] += 0.5
    refreshed = get_sorted_dist_list(atoms1)
    assert refreshed is not first
    assert _fp_store(atoms1)["pair_cor"] is refreshed
    assert get_sorted_dist_list(atoms1) is refreshed


def test_sorted_dist_list_mic_matches_nested_get_distance() -> None:
    """MIC fingerprint via get_all_distances agrees with nested get_distance."""
    atoms = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.0, 2.5, 0.0],
            [2.5, 2.5, 0.0],
        ],
        cell=[5.0, 5.0, 20.0],
        pbc=[True, True, False],
    )
    vectorized = get_sorted_dist_list(atoms, mic=True)

    # Reference: nested ASE get_distance (legacy path)
    numbers = atoms.numbers
    ref: dict[tuple[int, int], list[float]] = {}
    unique_z = sorted(int(z) for z in set(numbers))
    for i_z, z1 in enumerate(unique_z):
        i_un = [i for i, z in enumerate(numbers) if z == z1]
        d = [
            atoms.get_distance(n1, n2, mic=True)
            for i, n1 in enumerate(i_un)
            for n2 in i_un[i + 1 :]
        ]
        d.sort()
        ref[(z1, z1)] = d
        for z2 in unique_z[i_z + 1 :]:
            j_un = [i for i, z in enumerate(numbers) if z == z2]
            d_cross = [
                atoms.get_distance(n1, n2, mic=True) for n1 in i_un for n2 in j_un
            ]
            d_cross.sort()
            ref[(z1, z2)] = d_cross

    assert set(vectorized) == set(ref)
    for key in ref:
        assert np.allclose(vectorized[key], ref[key], atol=1e-10)

    # Non-MIC gas-phase fingerprint still works for the same geometry without PBC
    gas = atoms.copy()
    gas.set_pbc(False)
    gas_fp = _compute_sorted_dist_list(gas, mic=False)
    assert (29, 29) in gas_fp
    assert len(gas_fp[(29, 29)]) == 6


def _with_raw_score(atoms: Atoms, energy: float) -> Atoms:
    set_tags(atoms, raw_score=-float(energy))
    return atoms


def test_uniqueness_settings_from_mapping_defaults_and_overrides() -> None:
    defaults = uniqueness_settings_from_mapping(None)
    assert defaults.comparator_tol == pytest.approx(DEFAULT_COMPARATOR_TOL)
    assert defaults.comparator_pair_cor_max == "auto"
    comp = create_geometry_comparator(n_top=3, settings=defaults, symbols=["H", "H"])
    assert comp.pair_cor_max == pytest.approx((DEFAULT_PAIR_COR_MAX / 2.72) * 0.62)

    overridden = uniqueness_settings_from_mapping(
        {"comparator_tol": None, "comparator_pair_cor_max": 0.4}
    )
    assert overridden.comparator_tol == pytest.approx(DEFAULT_COMPARATOR_TOL)
    assert overridden.comparator_pair_cor_max == pytest.approx(0.4)


def test_similarity_pair_cor_max_auto_uses_ts_bond_fraction() -> None:
    """TS mode 'auto' resolves to 0.1 A at Pt scale and scales down proportionally on light C/O/H."""
    pt_gate = resolve_pair_cor_max("auto", symbols=["Pt", "Pt"], ts_mode=True)
    assert pt_gate == pytest.approx(
        DEFAULT_TS_PAIR_COR_BOND_FRACTION * DEFAULT_REFERENCE_BOND_DIAMETER_A
    )
    assert pt_gate == pytest.approx(0.1)

    cho_syms = ["C", "O", "H"]
    cho_gate = resolve_pair_cor_max("auto", symbols=cho_syms, ts_mode=True)
    assert cho_gate == pytest.approx(
        DEFAULT_TS_PAIR_COR_BOND_FRACTION * mean_covalent_bond_length(cho_syms)
    )
    assert cho_gate < 0.06


def test_energy_and_structure_comparator_energy_and_geometry() -> None:
    same_geom = Atoms("Pt3", positions=POSITIONS)
    other_geom = Atoms(
        "Pt3", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.5, 4.3, 0.0]]
    )
    close = _with_raw_score(same_geom.copy(), 1.0)
    close_copy = _with_raw_score(same_geom.copy(), 1.001)
    far_same_geom = _with_raw_score(same_geom.copy(), 1.5)
    close_other = _with_raw_score(other_geom.copy(), 1.0)

    comp = EnergyAndStructureComparator(0.02, create_geometry_comparator(n_top=3))
    assert bool(comp.looks_like(close, close_copy)) is True
    assert bool(comp.looks_like(close, close_other)) is False
    assert bool(comp.looks_like(close, far_same_geom)) is False


def test_energy_and_structure_comparator_ignores_prefix_atoms() -> None:
    base = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.1, 0.0], [0.0, 0.0, 4.0]],
    )
    shifted = base.copy()
    shifted.positions[0] += [0.8, 0.0, 0.0]
    _with_raw_score(base, 1.0)
    _with_raw_score(shifted, 1.0)
    mobile_only = EnergyAndStructureComparator(
        0.02, create_geometry_comparator(n_top=3)
    )
    full = EnergyAndStructureComparator(0.02, create_geometry_comparator(n_top=4))
    assert bool(mobile_only.looks_like(base, shifted)) is True
    assert bool(full.looks_like(base, shifted)) is False


@pytest.mark.parametrize(
    "n_top,expected_slot",
    [
        (3, 0),  # n_top == len -> canonical full-structure slot
        (2, 2),  # n_top < len -> subset slot
    ],
)
def test_n_top_comparator_caches_on_original(n_top: int, expected_slot: int) -> None:
    """looks_like stores/reuses fingerprint cache on original atoms."""
    atoms = Atoms("Pt3", positions=POSITIONS)
    other = atoms.copy()
    other.positions[0, 0] += 1e-4
    comp = PureInteratomicDistanceComparator(n_top=n_top)

    comp.looks_like(atoms, other)
    assert "_scgo_sorted_dist_fp" not in atoms.info
    first = _fp_store(atoms, n_top=expected_slot)["pair_cor"]
    comp.looks_like(atoms, other)
    assert _fp_store(atoms, n_top=expected_slot)["pair_cor"] is first


@pytest.mark.parametrize("mic,n_top,atol", [(False, 5, 1e-10), (True, 4, 1e-8)])
def test_n_top_fingerprint_matches_sliced_reference(
    mic: bool, n_top: int, atol: float
) -> None:
    """n_top fingerprint on original equals old sliced-Atoms behavior."""
    if mic:
        base = fcc111("Pt", size=(2, 2, 3), vacuum=6.0, orthogonal=True)
    else:
        base = Atoms(
            ["Ag"] * 4 + ["O", "H", "O"],
            positions=[[i * 2.5, 0, 0] for i in range(7)],
        )

    ref = get_sorted_dist_list(base[-n_top:], mic=mic, n_top=0)
    result = get_sorted_dist_list(base, mic=mic, n_top=n_top)
    assert set(ref.keys()) == set(result.keys())
    for elem in ref:
        assert np.allclose(ref[elem], result[elem], atol=atol), f"Mismatch for {elem}"


def test_different_n_top_keys_coexist_in_cache() -> None:
    """Full-atom and n_top fingerprints coexist without eviction."""
    atoms = Atoms("Pt4", positions=[[i * 2.5, 0, 0] for i in range(4)])
    full_fp = get_sorted_dist_list(atoms, mic=False, n_top=0)
    top2_fp = get_sorted_dist_list(atoms, mic=False, n_top=2)
    assert _fp_store(atoms, n_top=0).get("pair_cor") is full_fp
    assert _fp_store(atoms, n_top=2).get("pair_cor") is top2_fp


def test_old_flat_cache_format_gracefully_replaced() -> None:
    """An atoms.info with the old flat-dict cache must not crash; new entry wins."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    # Simulate old flat-format cache with stale distance
    atoms.info["_scgo_sorted_dist_fp"] = {
        "pair_cor": {78: np.array([9.9])},
        "mic": False,
        "dirty_token": (),
        "content_key": (),
    }
    # Must not raise and must return a fresh fingerprint without writing back
    # to atoms.info (cache lives exclusively on private attribute).
    result = get_sorted_dist_list(atoms, mic=False)
    assert list(result.keys()) == [(78, 78)]
    np.testing.assert_allclose(result[(78, 78)], np.array([2.5]))
    assert _fp_store(atoms, n_top=0)["pair_cor"] is result


def _pt4_cluster() -> Atoms:
    return Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.2, 0.0],
            [1.25, 0.7, 2.0],
        ],
    )


def test_get_differences_symmetric_at_uniform_scale() -> None:
    """A 5% scale scores 0.05 in both argument orders and misses the gate."""
    base = _pt4_cluster()
    scaled = base.copy()
    scaled.positions[:] = base.positions * 1.05
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, len(base))])
    comparators = (
        PureInteratomicDistanceComparator(),
        PureInteratomicDistanceComparator(blocks=blocks),
    )
    for comp in comparators:
        forward = comp.get_differences(base, scaled)
        reverse = comp.get_differences(scaled, base)
        assert forward == pytest.approx(reverse)
        assert forward[0] == pytest.approx(0.05)
        assert comp.looks_like(base, scaled) is False
        assert comp.looks_like(scaled, base) is False


def test_collapsed_geometry_does_not_match_a_real_cluster() -> None:
    """A point-collapsed cluster is not a duplicate of a real one, either way."""
    real = _pt4_cluster()
    collapsed = real.copy()
    collapsed.positions[:] = 0.0
    longest = float(
        np.max(np.linalg.norm(real.positions[:, None, :] - real.positions, axis=-1))
    )
    comp = PureInteratomicDistanceComparator()
    assert comp.looks_like(collapsed, real) is False
    assert comp.looks_like(real, collapsed) is False
    for left, right in ((collapsed, real), (real, collapsed)):
        _cum, max_diff = comp.get_differences(left, right)
        assert max_diff == pytest.approx(longest)
    collapsed_copy = collapsed.copy()
    assert comp.looks_like(collapsed, collapsed_copy) is True
    assert comp.get_differences(collapsed, collapsed_copy) == pytest.approx((0.0, 0.0))


def _shift_middle_atom_zero_sum(atoms: Atoms) -> None:
    """+1.5 Å in x and -1.5 Å in y on a middle atom; the coordinate sum stays put."""
    pos = atoms.arrays["positions"]
    flat0 = float(pos.flat[0])
    flat_last = float(pos.flat[-1])
    coord_sum = float(pos.sum())
    pos[1, 0] += 1.5
    pos[1, 1] -= 1.5
    assert pos.flat[0] == flat0
    assert pos.flat[-1] == flat_last
    assert float(pos.sum()) == pytest.approx(coord_sum)


def test_sorted_dist_cache_invalidates_zero_sum_inplace_edit() -> None:
    atoms = _pt4_cluster()
    first = get_sorted_dist_list(atoms)
    _shift_middle_atom_zero_sum(atoms)
    refreshed = get_sorted_dist_list(atoms)
    assert refreshed is not first
    forced = _compute_sorted_dist_list(atoms, mic=False)
    assert set(refreshed) == set(forced)
    for elem in forced:
        assert np.allclose(refreshed[elem], forced[elem])


def test_block_distance_cache_invalidates_zero_sum_inplace_edit() -> None:
    atoms = _pt4_cluster()
    blocks = ComparatorBlocks.from_ranges([("deposit", 0, len(atoms))])
    first = get_block_distance_units(atoms, mic=False, blocks=blocks)
    _shift_middle_atom_zero_sum(atoms)
    refreshed = get_block_distance_units(atoms, mic=False, blocks=blocks)
    assert refreshed is not first
    forced = _compute_block_distance_units(atoms, False, blocks)
    assert set(refreshed) == set(forced)
    for key in forced:
        assert np.allclose(refreshed[key], forced[key])


def test_heteronuclear_gas_cluster_comparator_detects_cross_element_moves() -> None:
    """Non-block production comparator distinguishes heteronuclear geometries (F1)."""
    from scgo.algorithms.ga_common import resolve_run_uniqueness_comparator

    # All-singleton heteronuclear cluster
    a1 = Atoms(
        "PtPdCoAg",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
    )
    comp, _settings, blocks = resolve_run_uniqueness_comparator(
        system_type="gas_cluster",
        n_atoms=len(a1),
        surface_config=None,
        adsorbate_definition=None,
        comparator_tol=0.05,
        comparator_pair_cor_max="auto",
        comparator_component_weights=None,
        comparator_cross_weight=1.0,
        comparator_n_top=None,
        effective_n_top=len(a1),
        mic=False,
        symbols=a1.get_chemical_symbols(),
    )
    assert blocks is None
    a2 = a1.copy()
    a2.positions[3, 2] = 11.5
    assert comp.looks_like(a1, a2) is False
    cum_diff, max_diff = comp.get_differences(a1, a2)
    assert cum_diff > 0.0
    assert max_diff > 5.0

    # Partial-singleton cluster with identical homonuclear Pt-Pt distance
    b1 = Atoms(
        "Pt2CoPd",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 2.0, 0.0], [1.2, 0.0, 2.0]],
    )
    comp_b, _, blocks_b = resolve_run_uniqueness_comparator(
        system_type="gas_cluster",
        n_atoms=len(b1),
        surface_config=None,
        adsorbate_definition=None,
        comparator_tol=0.05,
        comparator_pair_cor_max="auto",
        comparator_component_weights=None,
        comparator_cross_weight=1.0,
        comparator_n_top=None,
        effective_n_top=len(b1),
        mic=False,
        symbols=b1.get_chemical_symbols(),
    )
    assert blocks_b is None
    b2 = b1.copy()
    b2.positions[2, 1] = 8.0
    b2.positions[3, 2] = 8.0
    assert comp_b.looks_like(b1, b2) is False
    b_cum, b_max = comp_b.get_differences(b1, b2)
    assert b_cum > 0.0
    assert b_max > 3.0


def test_comparator_parameter_guards_and_dedup_cache_marker_strip() -> None:
    """Reject pair_cor_max <= 0 and n_top < 0; support n_top=0 dedup and strip legacy cache key."""
    from scgo.utils.helpers import filter_unique_minima, prepare_atoms_for_xyz_export

    with pytest.raises(SCGOValidationError):
        resolve_pair_cor_max(0.0)
    with pytest.raises(SCGOValidationError):
        PureInteratomicDistanceComparator(pair_cor_max=0.0)
    with pytest.raises(SCGOValidationError, match="n_top"):
        PureInteratomicDistanceComparator(n_top=-1)

    atoms4 = Atoms(
        "Pt2OH", positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 3.0]]
    )
    unique = filter_unique_minima(
        [(-1.0, atoms4.copy())], n_top=0, comparator_pair_cor_max="auto"
    )
    assert len(unique) == 1

    dirty = atoms4.copy()
    dirty.info["_scgo_sorted_dist_fp"] = "cached"
    exported = prepare_atoms_for_xyz_export(dirty)
    assert "_scgo_sorted_dist_fp" not in exported.info


def test_comparators_reject_nan_and_invalid_tolerances(pt2_atoms: Atoms) -> None:
    comp = PureInteratomicDistanceComparator()
    bad_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    cum_diff, max_diff = comp.get_differences(pt2_atoms, bad_atoms)
    assert math.isnan(max_diff)
    assert math.isnan(cum_diff)
    assert comp.looks_like(pt2_atoms, bad_atoms) is False

    for bad_tol in (float("nan"), -0.1):
        with pytest.raises(SCGOValidationError):
            EnergyAndStructureComparator(
                energy_tolerance=bad_tol,
                structure_comparator=comp,
            )

    a1 = pt2_atoms.copy()
    a2 = pt2_atoms.copy()
    # Bypass set_tags (which rejects non-finite values) to test comparator guard.
    a1.info["key_value_pairs"] = {"raw_score": float("nan")}
    a2.info["key_value_pairs"] = {"raw_score": float("nan")}
    e_comp = EnergyAndStructureComparator(
        energy_tolerance=0.1,
        structure_comparator=comp,
    )
    assert e_comp.looks_like(a1, a2) is False
