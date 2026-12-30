"""RNG helper utilities tests."""

import numpy as np
import pytest

from scgo.ase_ga_patches.mutations import (
    PermutationMutation,
    RattleMutation,
)
from scgo.exceptions import SCGOValidationError
from scgo.utils.rng_helpers import create_child_rng, ensure_rng, offspring_rng_triple


class TestEnsureRng:
    """Tests for ensure_rng function."""

    @pytest.mark.reproducibility
    @pytest.mark.parametrize("seed", [0, 42, 2**63 - 1])
    def test_seeded_reproducibility(self, seed: int) -> None:
        rng1 = ensure_rng(seed)
        rng2 = ensure_rng(seed)
        expected = np.random.default_rng(seed)
        assert isinstance(rng1, np.random.Generator)
        seq1 = rng1.integers(0, 10**9, size=6).tolist()
        assert seq1 == rng2.integers(0, 10**9, size=6).tolist()
        assert seq1 == expected.integers(0, 10**9, size=6).tolist()

    def test_none_and_distinct_seeds(self) -> None:
        rng_a, rng_b = ensure_rng(None), ensure_rng(None)
        assert isinstance(rng_a, np.random.Generator) and rng_a is not rng_b
        # Independent OS-entropy draws must not collapse to identical fixed sequences.
        assert rng_a.random(6).tolist() != rng_b.random(6).tolist()
        assert ensure_rng(42).random(5).tolist() != ensure_rng(123).random(5).tolist()


class TestCreateChildRng:
    """create_child_rng tests."""

    @pytest.mark.reproducibility
    def test_determinism_independence_and_nesting(self) -> None:
        p1, p2 = np.random.default_rng(42), np.random.default_rng(42)
        c1, c2 = create_child_rng(p1), create_child_rng(p2)
        expected_seed = int(np.random.default_rng(42).integers(0, 2**63 - 1))
        assert isinstance(c1, np.random.Generator) and c1 is not p1
        assert [c1.random() for _ in range(5)] == [c2.random() for _ in range(5)]
        assert create_child_rng(np.random.default_rng(42)).random() == (
            np.random.default_rng(expected_seed).random()
        )
        sibling = create_child_rng(p1)
        grandchild = create_child_rng(c1)
        streams = [
            [g.random() for _ in range(5)] for g in (p1, c1, sibling, grandchild)
        ]
        assert len({tuple(s) for s in streams}) == 4


class TestOffspringRngTriple:
    """offspring_rng_triple tests."""

    def test_three_streams_differ(self):
        pairing_rng, operator_rng, decision_rng = offspring_rng_triple(42)
        draws = [
            [rng.random() for _ in range(10)]
            for rng in (pairing_rng, operator_rng, decision_rng)
        ]
        assert draws[0] != draws[1]
        assert draws[1] != draws[2]
        assert draws[0] != draws[2]

    def test_reproducible_from_task_seed(self):
        triple_a = offspring_rng_triple(999)
        triple_b = offspring_rng_triple(999)
        for rng_a, rng_b in zip(triple_a, triple_b, strict=True):
            assert [rng_a.random() for _ in range(5)] == [
                rng_b.random() for _ in range(5)
            ]


def test_rattle_mutation_deterministic_and_accepts_generator(pt3_atoms):
    # Operator-level determinism: same seed -> same mutation
    rng1 = np.random.default_rng(2021)
    rng2 = np.random.default_rng(2021)

    # Minimal blmin to avoid KeyError checks
    pt = 78
    blmin = {(pt, pt): 0.1}

    mut1 = RattleMutation(
        blmin=blmin, n_top=3, system_type="gas_cluster", rattle_strength=0.1, rng=rng1
    )
    mut2 = RattleMutation(
        blmin=blmin, n_top=3, system_type="gas_cluster", rattle_strength=0.1, rng=rng2
    )

    a = pt3_atoms.copy()
    m1 = mut1.mutate(a)
    m2 = mut2.mutate(a)

    assert m1 is not None
    assert m2 is not None
    assert np.allclose(m1.get_positions(), m2.get_positions())


def test_mutation_constructors_reject_legacy_randomstate():
    import numpy as _np

    with pytest.raises(
        SCGOValidationError, match="rng must be an instance of numpy.random.Generator"
    ):
        RattleMutation(
            blmin={}, n_top=2, system_type="gas_cluster", rng=_np.random.RandomState(1)
        )

    with pytest.raises(
        SCGOValidationError, match="rng must be an instance of numpy.random.Generator"
    ):
        PermutationMutation(
            n_top=2, system_type="gas_cluster", rng=_np.random.RandomState(1)
        )


def test_ga_go_rejects_legacy_randomstate(tmp_path):
    import numpy as _np
    from ase.calculators.emt import EMT

    from scgo.algorithms import ga_go

    with pytest.raises(
        SCGOValidationError, match="rng must be an instance of numpy.random.Generator"
    ):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path),
            calculator=EMT(),
            niter=1,
            population_size=2,
            niter_local_relaxation=1,
            mutation_probability=0.1,
            rng=_np.random.RandomState(42),
            clean=True,
        )
