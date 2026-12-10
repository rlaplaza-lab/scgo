"""Regression tests for the multi-element template weight penalty.

``MULTI_ELEMENT_TEMPLATE_PENALTY`` (0.9) is applied multiplicatively to template
weights for multi-element clusters so low-base template types (``cube``,
``tetrahedron``, and Wyckoff ``symmetry:*`` templates at 0.6) stay strictly
positive rather than clamping to zero or going negative.
"""

import numpy as np
import pytest

from scgo.initialization import initializers as initializers_module
from scgo.initialization.initialization_config import (
    CONNECTIVITY_FACTOR,
    MIN_DISTANCE_FACTOR_DEFAULT,
    MULTI_ELEMENT_TEMPLATE_PENALTY,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    SYMMETRY_TEMPLATE_BASE_WEIGHT,
    TEMPLATE_BASE_WEIGHTS,
)
from scgo.initialization.initializers import (
    _calculate_template_weight,
    _try_template_generation,
)
from scgo.initialization.templates import generate_template_matches

MULTI_ELEMENT_COMPOSITION_8 = ["Pt"] * 4 + ["Au"] * 4


class TestTemplateWeightNonNegative:
    """The per-template weight must never go below zero."""

    @pytest.mark.parametrize(
        "template_type", [*sorted(TEMPLATE_BASE_WEIGHTS), "symmetry:Cs", "symmetry:Oh"]
    )
    @pytest.mark.parametrize("total_candidates", [1, 2, 3, 5, 10])
    def test_weight_positive_for_multi_element(self, template_type, total_candidates):
        """Multi-element runs keep every template type (including symmetry:*) positive."""
        counts = {template_type: total_candidates}
        weight = _calculate_template_weight(
            template_type,
            n_unique_elements=2,
            template_type_counts=counts,
            total_candidates=total_candidates,
        )
        assert weight > 0.0

    def test_low_base_weight_types_stay_positive_and_discounted(self):
        """Low-base templates (cube, tetrahedron, symmetry:*) stay >0 and discounted."""
        counts = {"cube": 1, "symmetry:Cs": 1, "icosahedron": 1}
        for template_type in ("cube", "symmetry:Cs", "icosahedron"):
            single_w = _calculate_template_weight(
                template_type,
                n_unique_elements=1,
                template_type_counts=counts,
                total_candidates=3,
            )
            multi_w = _calculate_template_weight(
                template_type,
                n_unique_elements=2,
                template_type_counts=counts,
                total_candidates=3,
            )
            assert multi_w > 0.0
            assert multi_w == pytest.approx(single_w * MULTI_ELEMENT_TEMPLATE_PENALTY)

        sym_w = _calculate_template_weight(
            "symmetry:Cs",
            n_unique_elements=2,
            template_type_counts={"symmetry:Cs": 1},
            total_candidates=1,
        )
        assert sym_w == pytest.approx(
            SYMMETRY_TEMPLATE_BASE_WEIGHT * MULTI_ELEMENT_TEMPLATE_PENALTY
        )

    def test_weights_form_valid_probability_vector(self):
        """Weights from a mixed pool normalize to a valid probability vector."""
        counts = {"cube": 1, "icosahedron": 1}
        weights = [
            _calculate_template_weight(
                template_type,
                n_unique_elements=2,
                template_type_counts=counts,
                total_candidates=2,
            )
            for template_type in ("cube", "icosahedron")
        ]
        total = sum(weights)
        assert total > 0
        probabilities = [w / total for w in weights]

        rng = np.random.default_rng(0)
        # Raised "probabilities are not non-negative" before the clamp fix.
        selected = int(rng.choice(len(probabilities), p=probabilities))
        assert 0 <= selected < len(probabilities)

    def test_single_element_weights_unchanged(self):
        """Single-element runs keep the unpenalized weight."""
        weight = _calculate_template_weight(
            "cube",
            n_unique_elements=1,
            template_type_counts={"cube": 1},
            total_candidates=1,
        )
        assert weight == pytest.approx(TEMPLATE_BASE_WEIGHTS["cube"])


class TestTemplateSelectionWithLowBasePool:
    """End-to-end selection with a pool dominated by low-base template types."""

    def _restricted_candidates(self):
        """Return a two-template pool containing the low-base ``cube`` type."""
        rng = np.random.default_rng(7)
        candidates = generate_template_matches(
            composition=MULTI_ELEMENT_COMPOSITION_8,
            n_atoms=8,
            rng=rng,
            cell_side=20.0,
        )
        by_type = {c.info.get("template_type"): c for c in candidates}
        assert "cube" in by_type, "expected a cube template for 8 atoms"
        assert "icosahedron" in by_type, "expected an icosahedron template for 8 atoms"
        return [by_type["cube"], by_type["icosahedron"]]

    def test_multi_element_template_generation_does_not_raise(self, monkeypatch):
        """Weighted selection succeeds when a low-base template is in the pool."""
        restricted = self._restricted_candidates()

        def _fake_matches(*_args, **_kwargs):
            return [c.copy() for c in restricted]

        monkeypatch.setattr(
            initializers_module, "generate_template_matches", _fake_matches
        )

        result = _try_template_generation(
            composition=list(MULTI_ELEMENT_COMPOSITION_8),
            n_atoms=8,
            cell_side=20.0,
            rng=np.random.default_rng(3),
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert result is not None
        assert len(result) == 8
