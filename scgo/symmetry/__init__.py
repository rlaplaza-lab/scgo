"""Cluster point-group symmetry via libmolsymm.

Heavy molsymm-backed modules load lazily so ``from scgo.symmetry.operators
import stamp_operator_symmetry`` does not import the native library.
"""

from __future__ import annotations

from scgo.utils.lazy_exports import lazy_submodule_dir, lazy_submodule_getattr

__all__ = [
    "ClusterSymmetry",
    "DualSymmetricPairing",
    "FragmentThenStructuralPairing",
    "PointGroupProjection",
    "SymmetricCoreMutation",
    "SymmetricCorePairing",
    "SymmetryFragmentMutation",
    "SymmetryFragmentPairing",
    "SymmetryOperatorMutation",
    "analyze_cluster_symmetry",
    "apply_point_group_validation",
    "apply_symmetry_tags",
    "assemble_symmetric_seeds",
    "attach_point_group_constraint",
    "bh_uses_representative_moves",
    "blend_core_representatives",
    "build_symmetric_cluster",
    "build_wyckoff_cluster",
    "combine_seeds_symmetric",
    "contains_required_point_group",
    "filter_template_for_point_group",
    "grow_or_combine_seeds_symmetric",
    "iter_finite_point_groups",
    "displace_core_representatives_along_free_axes",
    "enforce_exact_symmetry",
    "exchange_core_fragments",
    "extract_cluster_core",
    "is_symmetry_broken",
    "mutate_core_fragment",
    "mutate_core_operators",
    "mutate_core_representatives",
    "normalize_point_group",
    "operator_symmetry_active",
    "point_group_applies",
    "preserve_mutant_symmetry",
    "read_symmetry_tags",
    "rescue_exact_seed_for_point_group",
    "resolve_core_bounds",
    "screen_exact_candidates_for_point_group",
    "screen_sub_candidates_for_point_group",
    "stamp_operator_symmetry",
    "stamp_pairing_symmetry",
    "symmetrize_cluster_core",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ClusterSymmetry": ("scgo.symmetry.analyze", "ClusterSymmetry"),
    "DualSymmetricPairing": ("scgo.symmetry.operators", "DualSymmetricPairing"),
    "FragmentThenStructuralPairing": (
        "scgo.symmetry.operators",
        "FragmentThenStructuralPairing",
    ),
    "PointGroupProjection": ("scgo.symmetry.constraints", "PointGroupProjection"),
    "SymmetricCoreMutation": ("scgo.symmetry.operators", "SymmetricCoreMutation"),
    "SymmetricCorePairing": ("scgo.symmetry.operators", "SymmetricCorePairing"),
    "SymmetryFragmentMutation": (
        "scgo.symmetry.operators",
        "SymmetryFragmentMutation",
    ),
    "SymmetryFragmentPairing": (
        "scgo.symmetry.operators",
        "SymmetryFragmentPairing",
    ),
    "SymmetryOperatorMutation": (
        "scgo.symmetry.operators",
        "SymmetryOperatorMutation",
    ),
    "analyze_cluster_symmetry": ("scgo.symmetry.analyze", "analyze_cluster_symmetry"),
    "apply_point_group_validation": (
        "scgo.symmetry.validate",
        "apply_point_group_validation",
    ),
    "apply_symmetry_tags": ("scgo.symmetry.metadata", "apply_symmetry_tags"),
    "assemble_symmetric_seeds": (
        "scgo.symmetry.seed_symmetry",
        "assemble_symmetric_seeds",
    ),
    "attach_point_group_constraint": (
        "scgo.symmetry.constraints",
        "attach_point_group_constraint",
    ),
    "bh_uses_representative_moves": (
        "scgo.symmetry.operators",
        "bh_uses_representative_moves",
    ),
    "blend_core_representatives": (
        "scgo.symmetry.representatives",
        "blend_core_representatives",
    ),
    "build_symmetric_cluster": ("scgo.symmetry.assembly", "build_symmetric_cluster"),
    "build_wyckoff_cluster": ("scgo.symmetry.assembly", "build_wyckoff_cluster"),
    "combine_seeds_symmetric": (
        "scgo.symmetry.seed_symmetry",
        "combine_seeds_symmetric",
    ),
    "contains_required_point_group": (
        "scgo.symmetry.policy",
        "contains_required_point_group",
    ),
    "filter_template_for_point_group": (
        "scgo.symmetry.seed_symmetry",
        "filter_template_for_point_group",
    ),
    "grow_or_combine_seeds_symmetric": (
        "scgo.symmetry.seed_symmetry",
        "grow_or_combine_seeds_symmetric",
    ),
    "iter_finite_point_groups": ("scgo.symmetry.policy", "iter_finite_point_groups"),
    "displace_core_representatives_along_free_axes": (
        "scgo.symmetry.representatives",
        "displace_core_representatives_along_free_axes",
    ),
    "enforce_exact_symmetry": ("scgo.symmetry.policy", "enforce_exact_symmetry"),
    "exchange_core_fragments": (
        "scgo.symmetry.fragment_moves",
        "exchange_core_fragments",
    ),
    "extract_cluster_core": ("scgo.symmetry.analyze", "extract_cluster_core"),
    "is_symmetry_broken": ("scgo.symmetry.metadata", "is_symmetry_broken"),
    "mutate_core_fragment": ("scgo.symmetry.fragment_moves", "mutate_core_fragment"),
    "mutate_core_operators": (
        "scgo.symmetry.fragment_moves",
        "mutate_core_operators",
    ),
    "mutate_core_representatives": (
        "scgo.symmetry.representatives",
        "mutate_core_representatives",
    ),
    "normalize_point_group": ("scgo.symmetry.policy", "normalize_point_group"),
    "operator_symmetry_active": (
        "scgo.symmetry.operators",
        "operator_symmetry_active",
    ),
    "point_group_applies": ("scgo.symmetry.policy", "point_group_applies"),
    "preserve_mutant_symmetry": (
        "scgo.symmetry.operators",
        "preserve_mutant_symmetry",
    ),
    "read_symmetry_tags": ("scgo.symmetry.metadata", "read_symmetry_tags"),
    "rescue_exact_seed_for_point_group": (
        "scgo.symmetry.seed_symmetry",
        "rescue_exact_seed_for_point_group",
    ),
    "resolve_core_bounds": ("scgo.symmetry.analyze", "resolve_core_bounds"),
    "screen_exact_candidates_for_point_group": (
        "scgo.symmetry.seed_symmetry",
        "screen_exact_candidates_for_point_group",
    ),
    "screen_sub_candidates_for_point_group": (
        "scgo.symmetry.seed_symmetry",
        "screen_sub_candidates_for_point_group",
    ),
    "stamp_operator_symmetry": (
        "scgo.symmetry.operators",
        "stamp_operator_symmetry",
    ),
    "stamp_pairing_symmetry": ("scgo.symmetry.operators", "stamp_pairing_symmetry"),
    "symmetrize_cluster_core": (
        "scgo.symmetry.representatives",
        "symmetrize_cluster_core",
    ),
}

__getattr__ = lazy_submodule_getattr(globals(), _LAZY_ATTRS, cache=True)
__dir__ = lazy_submodule_dir(__all__)
