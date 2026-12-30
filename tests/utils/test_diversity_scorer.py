"""Unit tests for DiversityScorer."""

import numpy as np
import pytest
from ase import Atoms

from scgo.utils.comparators import PureInteratomicDistanceComparator
from scgo.utils.diversity_scorer import DiversityScorer


def test_diversity_scorer_lifecycle_and_scoring():
    """Init, add_reference, len(), descriptor shape, and relative scoring."""
    ref1 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]])
    ref2 = Atoms("Pt3", positions=[[0, 0, 0], [3, 0, 0], [0, 3, 0]])
    scorer = DiversityScorer([ref1], PureInteratomicDistanceComparator())
    assert len(scorer) == 1
    scorer.add_reference(ref2)
    assert len(scorer) == 2
    assert scorer._ref_descriptors is not None
    assert scorer._ref_descriptors.shape[0] == 2
    assert scorer._ref_descriptors.shape[1] > 0

    score_same = scorer.score(ref1.copy())
    score_diff = scorer.score(Atoms("Pt3", positions=[[0, 0, 0], [5, 0, 0], [0, 5, 0]]))
    assert np.isfinite(score_same) and np.isfinite(score_diff)
    assert score_diff > score_same >= 0.0


def test_diversity_scorer_empty_references():
    """Test scorer with no references returns 0."""
    scorer = DiversityScorer([], PureInteratomicDistanceComparator())
    assert len(scorer) == 0
    assert scorer._ref_descriptors is None
    assert scorer.score(
        Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    ) == pytest.approx(0.0, abs=1e-8)


def test_diversity_scorer_pairwise_handles_out_of_bounds_window():
    """Mixed-size candidate smaller than comparator window returns 0.0 cleanly."""
    ref1 = Atoms("Pt4", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0], [1, 1, 2]])
    ref2 = Atoms(
        "Pt5", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0], [1, 1, 2], [2, 2, 2]]
    )
    cmp = PureInteratomicDistanceComparator(index_start=1, index_stop=4)
    scorer = DiversityScorer([ref1, ref2], cmp)
    tiny = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
    assert scorer.score(tiny) == 0.0


def test_diversity_scorer_different_compositions():
    """Test scorer handles different compositions gracefully."""
    ref1 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]])

    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([ref1], comparator)

    # Mismatched atom count and mismatched stoichiometry are non-comparable -> 0.0
    cand_diff_n = Atoms("Pt4", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0], [0, 0, 2]])
    assert scorer.score(cand_diff_n) == 0.0
    cand_diff_comp = Atoms("Pt2Au", positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.2, 0]])
    assert scorer.score(cand_diff_comp) == 0.0

    # Distorted same-composition candidate produces finite positive score
    cand_same = Atoms("Pt3", positions=[[0, 0, 0], [3.0, 0, 0], [1.5, 3.0, 0]])
    score = scorer.score(cand_same)
    assert np.isfinite(score)
    assert score > 0.0


def test_diversity_scorer_vectorized_parity(rng):
    """Vectorized scoring matches pairwise scoring to floating-point precision."""
    n_refs = 50
    references = [Atoms("Pt5", positions=rng.random((5, 3)) * 5) for _ in range(n_refs)]

    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer(references, comparator)
    assert scorer._ref_descriptors is not None
    assert scorer._ragged is False

    candidate = Atoms("Pt5", positions=rng.random((5, 3)) * 5)
    vec_score = scorer.score(candidate)
    pair_score = scorer._score_pairwise(candidate)

    assert np.isfinite(vec_score)
    assert vec_score > 0.0
    assert vec_score == pytest.approx(pair_score, abs=1e-12)


def test_diversity_scorer_average_dissimilarity():
    """Test that score computes average dissimilarity correctly."""
    # Create references with known distances
    ref1 = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])  # Distance = 1.0
    ref2 = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])  # Distance = 2.0

    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([ref1, ref2], comparator)

    # Candidate with distance = 3.0 (different from both)
    candidate = Atoms("Pt2", positions=[[0, 0, 0], [3, 0, 0]])

    score = scorer.score(candidate)

    # Normalized dissimilarity:
    # ref1 (d=1): cum_diff = 2/1 = 2.0, max_diff/d_cov = 2.0/2.72
    # ref2 (d=2): cum_diff = 1/2 = 0.5, max_diff/d_cov = 1.0/2.72
    expected = 0.5 * ((2.0 + 0.5 * (2.0 / 2.72)) + (0.5 + 0.5 * (1.0 / 2.72)))
    assert score == pytest.approx(expected)
    assert score == pytest.approx(scorer._score_pairwise(candidate), rel=1e-12)


def test_diversity_scorer_vectorized_matches_pairwise_for_alloy_and_blocks(rng):
    """Vectorized DiversityScorer.score must match _score_pairwise exactly."""
    from scgo.utils.comparators import ComparatorBlocks

    refs = [Atoms("Pt3Au2", positions=rng.random((5, 3)) * 5.0) for _ in range(6)]
    cand = Atoms("Pt3Au2", positions=rng.random((5, 3)) * 5.0)
    scorer = DiversityScorer(refs, PureInteratomicDistanceComparator(n_top=5))
    assert scorer.score(cand) == pytest.approx(
        scorer._score_pairwise(cand), rel=1e-12, abs=1e-12
    )

    blocks = ComparatorBlocks.from_ranges([("mobile_slab", 0, 2), ("deposit", 2, 5)])
    block_comp = PureInteratomicDistanceComparator(
        n_top=5,
        blocks=blocks,
        component_weights={"mobile_slab": 0.2, "deposit": 1.0},
        cross_weight=1.0,
    )
    block_scorer = DiversityScorer(refs, block_comp)
    assert block_scorer.score(cand) == pytest.approx(
        block_scorer._score_pairwise(cand), rel=1e-12, abs=1e-12
    )


def test_ragged_descriptors_fall_back_to_finite_pairwise_score():
    """Ragged references avoid np.array ValueError and yield a finite pairwise score."""
    ref1 = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
    ref2 = Atoms("Pt4", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0], [0, 0, 2]])

    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([ref1, ref2], comparator)

    assert scorer._ref_descriptors is None
    assert len(scorer) == 2

    score = scorer.score(
        Atoms("Pt4", positions=[[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3]])
    )
    assert isinstance(score, float)
    assert np.isfinite(score)
    assert score > 0.0


def test_compute_descriptors_returns_none_for_mixed_lengths(monkeypatch):
    """Explicitly mixed-length descriptors return None (zero-diversity path)."""
    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([], comparator)

    structures = [
        Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]]),
        Atoms("Pt3", positions=[[0, 0, 0], [3, 0, 0], [0, 3, 0]]),
    ]
    lengths = iter([3, 5])
    monkeypatch.setattr(
        DiversityScorer,
        "_atoms_to_descriptor_with_layout",
        lambda self, atoms: (np.ones(n := next(lengths)), ((78, n),)),
    )

    matrix, layout, ragged = scorer._compute_descriptors_with_layout(structures)

    assert matrix is None
    assert layout is None
    assert ragged is True


def test_add_reference_recovers_from_ragged_references(monkeypatch):
    """Adding a reference after a ragged set stays ragged without recomputing."""
    ref1 = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
    ref2 = Atoms("Pt4", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0], [0, 0, 2]])

    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([ref1, ref2], comparator)
    assert scorer._ref_descriptors is None
    assert scorer._ragged is True

    calls = {"n": 0}
    orig = scorer._atoms_to_descriptor_with_layout

    def _counting(atoms):
        calls["n"] += 1
        return orig(atoms)

    monkeypatch.setattr(scorer, "_atoms_to_descriptor_with_layout", _counting)
    scorer.add_reference(Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]]))

    assert len(scorer) == 3
    assert scorer._ref_descriptors is None
    assert calls["n"] == 0


def test_score_empty_descriptor_single_atom_returns_zero():
    """Monatomic structures have empty distance descriptors and must not crash."""
    ref = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    cand = Atoms("Pt", positions=[[1.0, 0.0, 0.0]])
    scorer = DiversityScorer([ref], PureInteratomicDistanceComparator())
    assert scorer.score(cand) == pytest.approx(0.0)


def test_equal_length_different_element_layout_delegates_to_pairwise():
    """Pt3 and Au3 both have descriptor length 3 but different element layouts."""
    pt3 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.1, 0]])
    au3 = Atoms("Au3", positions=[[0, 0, 0], [5.0, 0, 0], [2.5, 4.3, 0]])
    scorer = DiversityScorer([pt3], PureInteratomicDistanceComparator())

    # Pairwise comparator reports (inf, inf) for different elements -> score 0.0.
    assert scorer.score(au3) == pytest.approx(0.0)

    # Mixed same-length references must also be treated as ragged.
    mixed = DiversityScorer([pt3, au3], PureInteratomicDistanceComparator())
    assert mixed._ragged is True
    assert mixed._ref_descriptors is None


def test_legacy_mode_honors_index_start_and_index_stop():
    """Legacy descriptor extraction respects comparator index_start/index_stop."""
    base = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.1, 0], [0, 0, 4.0]],
    )
    moved_prefix = base.copy()
    moved_prefix.positions[0, 0] += 3.0

    comp = PureInteratomicDistanceComparator(index_start=1, index_stop=4)
    scorer = DiversityScorer([base], comp)
    assert scorer.score(moved_prefix) == pytest.approx(0.0)


def test_add_reference_buffers_lazily_and_materializes_on_score():
    """Repeated add_reference buffers rows instead of calling vstack each time."""
    comparator = PureInteratomicDistanceComparator()
    scorer = DiversityScorer([], comparator)
    for d in (2.0, 2.5, 3.0):
        scorer.add_reference(Atoms("Pt2", positions=[[0, 0, 0], [d, 0, 0]]))

    assert len(scorer._pending_rows) == 3
    assert scorer._ref_matrix is None

    score = scorer.score(Atoms("Pt2", positions=[[0, 0, 0], [4.0, 0, 0]]))
    assert np.isfinite(score) and score > 0.0
    assert scorer._pending_rows == []
    assert scorer._ref_descriptors is not None
    assert scorer._ref_descriptors.shape == (3, 1)


def test_diversity_scorer_isolates_caller_atoms_and_ignores_non_finite(
    pt3_atoms: Atoms,
) -> None:
    ref1 = pt3_atoms.copy()
    ref2 = Atoms("Pt3", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 2.5, 0.0]])
    scorer = DiversityScorer(
        reference_structures=[],
        comparator=PureInteratomicDistanceComparator(),
    )
    scorer.add_reference(ref1)
    # Mutating caller Atoms must not mutate stored reference.
    ref1.positions[0, 0] = 999.0
    assert scorer.reference_structures[0].positions[0, 0] == pytest.approx(0.0)

    scorer.add_reference(ref2)
    cand = Atoms("Pt3", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.3, 2.3, 0.0]])
    finite_score = scorer.score(cand)
    assert np.isfinite(finite_score) and finite_score > 0.0

    # Inject a NaN reference descriptor row and verify score() ignores it.
    assert scorer._ref_matrix is not None
    scorer._ref_matrix[1, :] = float("nan")
    scorer._invalidate_ref_stats()
    score_with_nan = scorer.score(cand)
    assert np.isfinite(score_with_nan) and score_with_nan > 0.0


def test_diversity_scorer_ragged_switch_resets_ref_count_and_caches_stats() -> None:
    comp = PureInteratomicDistanceComparator()
    ref1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    ref2 = Atoms("Pt2", positions=[[0, 0, 0], [3.0, 0, 0]])
    cand = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])

    scorer = DiversityScorer([ref1], comp)
    s1 = scorer.score(cand)
    assert scorer._ref_unit_stats is not None
    scorer.add_reference(ref2)
    s2 = scorer.score(cand)
    assert s2 != pytest.approx(s1)

    # Switching to ragged layout resets _ref_count to 0 and keeps pairwise scoring working.
    scorer.add_reference(
        Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.0, 0]])
    )
    assert scorer._ragged is True
    assert scorer._ref_count == 0
    assert scorer.score(cand) == pytest.approx(s2)


def test_diversity_scorer_caches_ragged_reference_descriptors_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairwise ragged fallback extracts each matching reference descriptor at most once."""
    comp = PureInteratomicDistanceComparator()
    refs = [
        Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
        *[
            Atoms(
                "Pt3",
                positions=[[0, 0, 0], [2.5 + 0.1 * i, 0, 0], [1.2, 2.0, 0]],
            )
            for i in range(4)
        ],
    ]
    scorer = DiversityScorer(refs, comp)
    assert scorer._ragged is True

    calls = 0
    real_fn = scorer._atoms_to_descriptor_with_layout

    def _spy(atoms: Atoms):
        nonlocal calls
        calls += 1
        return real_fn(atoms)

    monkeypatch.setattr(scorer, "_atoms_to_descriptor_with_layout", _spy)
    cands = [
        Atoms("Pt3", positions=[[0, 0, 0], [2.6 + 0.05 * j, 0, 0], [1.1, 2.1, 0]])
        for j in range(6)
    ]
    scores = [scorer.score(c) for c in cands]
    assert all(np.isfinite(s) for s in scores)
    # 4 matching Pt3 references (cached once each) + 6 candidates = 10 calls (not 6 + 24 = 30).
    assert calls == 4 + 6


def test_add_reference_is_atomic_on_descriptor_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing descriptor calculation must not leave reference_structures out of sync."""
    comp = PureInteratomicDistanceComparator()
    ref1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    scorer = DiversityScorer([ref1], comp)
    assert len(scorer.reference_structures) == 1

    def _boom(_atoms: Atoms):
        raise RuntimeError("descriptor failed")

    monkeypatch.setattr(scorer, "_atoms_to_descriptor_with_layout", _boom)
    with pytest.raises(RuntimeError, match="descriptor failed"):
        scorer.add_reference(Atoms("Pt2", positions=[[0, 0, 0], [3.0, 0, 0]]))

    assert len(scorer.reference_structures) == 1
    assert len(scorer._pending_rows) == 0
    assert scorer._ref_matrix is not None and scorer._ref_matrix.shape[0] == 1
