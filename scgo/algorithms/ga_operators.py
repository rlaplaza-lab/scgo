"""GA pairing/mutation operator factories, adaptive weight resolution, and draw helpers."""

from __future__ import annotations

import math
import typing
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OperationSelector
from ase_ga.utilities import get_all_atom_types
from numpy.random import Generator

from scgo.algorithms.partition_metadata import (
    core_adsorbate_partition_counts,
    core_adsorbate_partition_details,
)
from scgo.ase_ga_patches.cutandsplicepairing import (
    CutAndSplicePairing,
    DualCutAndSplicePairing,
)
from scgo.ase_ga_patches.mutations import (
    AnisotropicRattleMutation,
    BreathingMutation,
    FlatteningMutation,
    InPlaneRotateMutation,
    InPlaneSlideMutation,
    MirrorMutation,
    PermutationMutation,
    RattleMutation,
    RotationalMutation,
    ShellSwapMutation,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    _CONNECTIVITY_CHECKED_KEY,
    validate_mutant_symmetry_and_connectivity,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.detach import FragmentDetachMutation
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.constants import (
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    is_auto_sentinel,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.operators import (
    DualSymmetricPairing,
    FragmentThenStructuralPairing,
    SymmetricCoreMutation,
    SymmetricCorePairing,
    SymmetryFragmentMutation,
    SymmetryFragmentPairing,
    SymmetryOperatorMutation,
    stamp_operator_symmetry,
    stamp_pairing_symmetry,
)
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    get_system_policy,
    uses_surface,
)
from scgo.utils.helpers import copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.mutation_weights import scale_weights_by_operator_credit
from scgo.utils.rng_helpers import create_child_rng, get_child_rng_or_none

logger = get_logger(__name__)

OPERATOR_PARTITION_SPECS: dict[str, tuple[str, float]] = {
    "flattening_core": ("flattening", 0.65),
    "flattening_ads": ("flattening", 0.35),
    "breathing_core": ("breathing", 0.65),
    "breathing_ads": ("breathing", 0.35),
    "in_plane_slide_core": ("in_plane_slide", 0.15),
    "in_plane_slide_ads": ("in_plane_slide", 0.15),
}

_UNSCOPED_PARTITION_FRACTION = 0.70


def create_ga_pairing(
    atoms_template: Atoms,
    n_to_optimize: int,
    rng: np.random.Generator | None = None,
    slab_atoms: Atoms | None = None,
    system_type: SystemType = "gas_cluster",
    *,
    composition: list[str] | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    exploratory_crossover_probability: float = 0.2,
    exploratory_minfrac: float | None = None,
    surface_normal_axis: int = 2,
    blmin: dict | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    freeze_core_geometry: bool = False,
) -> (
    CutAndSplicePairing
    | DualCutAndSplicePairing
    | DualSymmetricPairing
    | FragmentThenStructuralPairing
    | SymmetricCorePairing
):
    """Create a cut-and-splice (or symmetry-aware) pairing operator for GA evolution."""
    resolved_cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    n_core_sym = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )
    pg = normalize_point_group(target_point_group)
    if pg is not None and enforce_exact_symmetry(system_type):
        exact_sym_kw: dict[str, typing.Any] = {
            "system_type": system_type,
            "target_point_group": pg,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
            "n_slab": 0,
            "n_core": n_core_sym,
            "adsorbate_definition": adsorbate_definition,
            "connectivity_factor": resolved_cf,
        }
        return DualSymmetricPairing(
            SymmetryFragmentPairing(**exact_sym_kw, rng=get_child_rng_or_none(rng)),
            SymmetricCorePairing(**exact_sym_kw, rng=get_child_rng_or_none(rng)),
            primary_probability=0.5,
            rng=get_child_rng_or_none(rng),
            connectivity_factor=resolved_cf,
        )

    if not uses_surface(system_type) and slab_atoms is not None and len(slab_atoms) > 0:
        raise SCGOValidationError(
            f"Received non-empty slab_atoms with non-surface system_type={system_type!r}. "
            "Use a surface_* system type."
        )
    n_template = len(atoms_template)
    if uses_surface(system_type):
        if slab_atoms is None or len(slab_atoms) == 0:
            raise SCGOValidationError(
                "Surface system types require slab_atoms for pairing."
            )
        if n_template != len(slab_atoms) + n_to_optimize:
            raise SCGOValidationError(
                "atoms_template length must equal len(slab_atoms) + n_to_optimize "
                f"for surface GA, got {n_template}, slab={len(slab_atoms)}, "
                f"n_to_optimize={n_to_optimize}"
            )
        idx_top = range(len(slab_atoms), n_template)
    else:
        if n_template != n_to_optimize:
            raise SCGOValidationError(
                "atoms_template length must equal n_to_optimize for gas-phase GA"
            )
        idx_top = range(n_to_optimize)

    if blmin is None:
        top_z = list({int(atoms_template[i].number) for i in idx_top})
        all_atom_types = get_all_atom_types(atoms_template, top_z)
        blmin = build_blmin_from_zs(all_atom_types, ratio=BLMIN_RATIO_DEFAULT)

    if uses_surface(system_type) and slab_atoms is not None:
        slab = copy_atoms(slab_atoms)
    else:
        slab = Atoms(cell=atoms_template.get_cell(), pbc=atoms_template.get_pbc())
    min_parent_fraction: float = min(0.5, max(0.3, 2.0 / max(1, n_to_optimize)))
    child_rng_primary = get_child_rng_or_none(rng)

    use_partition_tags = False
    pairing_target_tags: list[int] | None = None
    if composition is not None:
        use_partition_tags = (
            core_adsorbate_partition_counts(
                system_type,
                composition,
                adsorbate_definition,
                allow_empty_core=get_system_policy(system_type).has_adsorbate,
            )
            is not None
        )
        if use_partition_tags and (
            system_type == "surface_adsorbate" or freeze_core_geometry
        ):
            part = core_adsorbate_partition_details(
                system_type,
                composition,
                adsorbate_definition,
                allow_empty_core=True,
            )
            if part is not None:
                n_core_part, ads_fragment_lengths = part
                ads_tags = list(range(1, len(ads_fragment_lengths) + 1))
                if system_type == "surface_adsorbate":
                    n_ads_total = sum(ads_fragment_lengths)
                    slab_core_syms = atoms_template.get_chemical_symbols()[
                        len(slab) : max(len(slab), n_template - n_ads_total)
                    ]
                else:
                    slab_core_syms = (
                        list(adsorbate_definition.core_symbols)
                        if (
                            adsorbate_definition is not None
                            and adsorbate_definition.core_symbols
                        )
                        else list(composition[:n_core_part])
                    )
                is_multimetallic_slab_ads = (
                    system_type == "surface_adsorbate"
                    and not freeze_core_geometry
                    and len(set(slab_core_syms)) > 1
                )
                pairing_target_tags = (
                    None
                    if is_multimetallic_slab_ads
                    else (ads_tags if ads_tags else None)
                )

    split_core_tag = use_partition_tags and pairing_target_tags is None

    def _cut_and_splice(
        minfrac: float,
        *,
        pairing_rng: Generator | None,
        prefer_unbalanced: bool = False,
    ) -> CutAndSplicePairing:
        return CutAndSplicePairing(  # type: ignore[arg-type]
            slab,
            n_to_optimize,
            blmin,
            minfrac=minfrac,
            rng=pairing_rng,
            system_type=system_type,
            use_tags=use_partition_tags,
            target_tags=pairing_target_tags,
            prefer_unbalanced=prefer_unbalanced,
            surface_normal_axis=surface_normal_axis,
            split_core_tag=split_core_tag,
        )

    expl_minfrac = (
        float(exploratory_minfrac)
        if exploratory_minfrac is not None
        else max(0.1, min_parent_fraction - 0.15)
    )
    if exploratory_crossover_probability <= 0.0 or math.isclose(
        expl_minfrac, min_parent_fraction
    ):
        pairing: CutAndSplicePairing | DualCutAndSplicePairing = _cut_and_splice(
            min_parent_fraction, pairing_rng=child_rng_primary
        )
    else:
        primary = _cut_and_splice(min_parent_fraction, pairing_rng=child_rng_primary)
        exploratory = _cut_and_splice(
            expl_minfrac,
            pairing_rng=get_child_rng_or_none(rng),
            prefer_unbalanced=True,
        )
        pairing = DualCutAndSplicePairing(
            primary,
            exploratory,
            exploratory_crossover_probability,
            rng=get_child_rng_or_none(rng),
        )
    n_slab_sym = (
        len(slab_atoms) if slab_atoms is not None and uses_surface(system_type) else 0
    )
    stamp_pairing_symmetry(
        pairing,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=resolved_cf,
    )
    if freeze_core_geometry:
        return pairing
    fragment = SymmetryFragmentPairing(
        system_type=system_type,
        target_point_group=None,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        rng=get_child_rng_or_none(rng),
        connectivity_factor=resolved_cf,
    )
    return FragmentThenStructuralPairing(fragment, pairing)


def _effective_operator_weight(
    name: str | None,
    operator_weights: dict[str, float],
    name_map: dict[str, int],
    *,
    core_fraction: float | None = None,
    ads_fraction: float | None = None,
) -> float:
    """Map base adaptive weights onto DOF-partitioned ``_core`` / ``_ads`` operator names."""
    if not name:
        return 0.0

    def _variant_frac(vname: str) -> float:
        root_k, default_f = OPERATOR_PARTITION_SPECS[vname]
        if root_k == "in_plane_slide":
            return default_f
        if vname.endswith("_core") and core_fraction is not None:
            return float(core_fraction)
        if vname.endswith("_ads") and ads_fraction is not None:
            return float(ads_fraction)
        return default_f

    partition_specs = OPERATOR_PARTITION_SPECS
    if name in operator_weights:
        allocated = float(operator_weights[name])
        peer_names = [
            n
            for n in name_map
            if n in partition_specs and partition_specs[n][0] == name
        ]
        if not peer_names:
            return allocated
        active_fraction = _UNSCOPED_PARTITION_FRACTION + sum(
            _variant_frac(n) for n in peer_names
        )
        return allocated * (_UNSCOPED_PARTITION_FRACTION / active_fraction)

    if name not in partition_specs:
        return 0.0

    root, _default_fraction = partition_specs[name]
    if root not in operator_weights:
        return 0.0

    peer_names = [
        n for n in name_map if n in partition_specs and partition_specs[n][0] == root
    ]
    if name not in peer_names:
        return 0.0

    allocated = float(operator_weights[root])
    fraction = _variant_frac(name)
    active_fraction = sum(_variant_frac(n) for n in peer_names) + (
        _UNSCOPED_PARTITION_FRACTION if root in name_map else 0.0
    )
    if active_fraction <= 0.0:
        return allocated / len(peer_names)
    return allocated * (fraction / active_fraction)


def unmatched_operator_weight_keys(
    operator_weights: dict[str, float],
    name_map: dict[str, int],
) -> list[str]:
    """Return weight-table keys that resolve to no registered operator."""
    covered: set[str] = set(name_map)
    for name in name_map:
        spec = OPERATOR_PARTITION_SPECS.get(name)
        if spec is not None:
            covered.add(spec[0])
    return sorted(key for key in operator_weights if key not in covered)


def _partitioned_mutation_kwargs_skeleton(
    *,
    blmin: dict,
    n_top: int,
    system_type: SystemType,
    rng: np.random.Generator | None,
    surface_normal_axis: int,
    **extra: typing.Any,
) -> dict[str, typing.Any]:
    """Shared constructor kwargs for surface-cluster partitioned mutations."""
    kw: dict[str, typing.Any] = {
        "blmin": blmin,
        "n_top": n_top,
        "system_type": system_type,
        "rng": get_child_rng_or_none(rng),
        "surface_normal_axis": surface_normal_axis,
    }
    kw.update(extra)
    return kw


def _apply_partition_variant_target_tags(
    kw: dict[str, typing.Any],
    variant: str,
    *,
    ads_tags: list[int],
) -> dict[str, typing.Any]:
    if variant == "core":
        return {**kw, "target_tags": [0]}
    if variant == "ads":
        return {**kw, "target_tags": ads_tags}
    return kw


def _append_partitioned_mutation(
    operators: list,
    name_map: dict[str, int],
    *,
    base_name: str,
    mutation_cls: type,
    use_partition_tags: bool,
    ads_tags: list[int],
    include_ads_variant: bool,
    include_core_variant: bool = True,
    kwargs_for: typing.Callable[[str], dict[str, typing.Any]],
) -> None:
    """Register a mutation as plain or ``_core`` / ``_ads`` partition variants."""
    if not use_partition_tags:
        operators.append(mutation_cls(**kwargs_for("plain")))
        name_map[base_name] = len(operators) - 1
        return
    if include_core_variant:
        operators.append(mutation_cls(**kwargs_for("core")))
        name_map[f"{base_name}_core"] = len(operators) - 1
    if include_ads_variant and ads_tags:
        operators.append(mutation_cls(**kwargs_for("ads")))
        name_map[f"{base_name}_ads"] = len(operators) - 1


def _core_symbols_for_operator_registration(
    composition: Sequence[str],
    *,
    has_adsorbate: bool,
    slab_is_search_target: bool,
    adsorbate_definition: AdsorbateDefinition | None,
) -> list[str]:
    """Resolve core / mobile-slab species list for alloy mutation registration."""
    if has_adsorbate and adsorbate_definition is not None:
        if adsorbate_definition.core_symbols:
            return [str(s) for s in adsorbate_definition.core_symbols]
        if slab_is_search_target:
            n_ads = len(adsorbate_definition.adsorbate_symbols)
            return [str(s) for s in composition[: max(0, len(composition) - n_ads)]]
        return []
    return [str(s) for s in composition]


def create_mutation_operators(
    composition: list[str],
    n_to_optimize: int,
    blmin: dict,
    rng: np.random.Generator | None = None,
    system_type: SystemType = "gas_cluster",
    *,
    n_slab: int = 0,
    surface_normal_axis: int = 2,
    rattle_strength: float | str = "auto",
    anisotropic_in_plane_strength: float | str = "auto",
    anisotropic_normal_strength: float | str = "auto",
    flattening_thickness_factor: float = 0.5,
    flattening_max_inner_attempts: int = 6,
    rotational_max_inner_attempts: int = 24,
    mirror_max_tries: int = 12,
    breathing_max_inner_attempts: int = 8,
    in_plane_slide_max_inner_attempts: int = 12,
    in_plane_slide_max_displacement: float | None = None,
    breathing_scale_min: float = 0.82,
    breathing_scale_max: float = 1.22,
    adsorbate_definition: AdsorbateDefinition | None = None,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> tuple[list, dict[str, int]]:
    """Create mutation operators once at start of GA."""
    if not uses_surface(system_type) and n_slab > 0:
        raise SCGOValidationError(
            f"Received n_slab > 0 with non-surface system_type={system_type!r}. "
            "Use a surface_* system type."
        )
    operators: list[typing.Any] = []
    name_map: dict[str, int] = {}
    policy = get_system_policy(system_type)
    partition_composition = list(composition)
    if policy.slab_is_search_target and policy.has_adsorbate and adsorbate_definition:
        ads = adsorbate_definition.adsorbate_symbols
        core = adsorbate_definition.core_symbols
        if isinstance(ads, list) and isinstance(core, list):
            partition_composition = [str(s) for s in core] + [str(s) for s in ads]
    part = core_adsorbate_partition_details(
        system_type,
        partition_composition,
        adsorbate_definition,
        allow_empty_core=policy.has_adsorbate,
    )
    use_partition_tags = part is not None
    ads_tags: list[int] = list(range(1, len(part[1]) + 1)) if part is not None else []

    ads_move_scale = (
        policy.adsorbate_move_scale if policy.constrain_adsorbate_moves else 1.0
    )
    shared_move_scale = 1.0 if use_partition_tags else ads_move_scale
    core_move_scale = 1.0 if use_partition_tags else ads_move_scale

    core_only_tags = [0] if use_partition_tags else None
    ads_only_rattle_tags = (
        ads_tags if (freeze_core_geometry and use_partition_tags and ads_tags) else None
    )
    include_cluster_shape_ops = not policy.slab_is_search_target

    avg_blmin = np.mean(list(blmin.values())) if blmin else 1.0
    default_max_displacement = 3.0 * (n_to_optimize ** (1.0 / 3.0) * avg_blmin)

    resolved_cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    split_core_for_ops = bool(use_partition_tags and not freeze_core_geometry)
    exact_pg = normalize_point_group(target_point_group)
    n_core_sym = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )
    n_slab_sym = int(n_slab) if n_slab is not None else 0

    def _sym_kw(pg_val: str | None) -> dict[str, typing.Any]:
        return {
            "system_type": system_type,
            "target_point_group": pg_val,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
            "n_slab": n_slab_sym,
            "n_core": n_core_sym,
            "adsorbate_definition": adsorbate_definition,
            "connectivity_factor": resolved_cf,
        }

    if exact_pg is not None and enforce_exact_symmetry(system_type):
        sym_kw = _sym_kw(exact_pg)
        exact_ops: list[typing.Any] = [
            SymmetricCoreMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
            SymmetryFragmentMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
        ]
        return exact_ops, {"rattle": 0, "symmetry_fragment": 1}

    eff_rattle_strength: float | str = (
        "auto"
        if is_auto_sentinel(rattle_strength)
        else float(rattle_strength) * shared_move_scale
    )
    rattle = RattleMutation(
        blmin,
        n_to_optimize,
        rattle_strength=eff_rattle_strength,
        rattle_prop=min(0.4, 0.4 * shared_move_scale),
        use_tags=use_partition_tags,
        target_tags=ads_only_rattle_tags,
        system_type=system_type,
        surface_normal_axis=surface_normal_axis,
        rng=get_child_rng_or_none(rng),
    )
    rattle._move_scale = shared_move_scale  # type: ignore[attr-defined]
    operators.append(rattle)
    name_map["rattle"] = 0

    def _add(name: str, op: typing.Any) -> None:
        operators.append(op)
        name_map[name] = len(operators) - 1

    core_comp = _core_symbols_for_operator_registration(
        composition,
        has_adsorbate=policy.has_adsorbate,
        slab_is_search_target=policy.slab_is_search_target,
        adsorbate_definition=adsorbate_definition,
    )
    if (
        len(set(core_comp)) > 1
        and policy.allow_composition_permutations
        and not freeze_core_geometry
    ):
        alloy_kw: dict[str, typing.Any] = {
            "blmin": blmin,
            "test_dist_to_slab": uses_surface(system_type),
            "use_tags": use_partition_tags,
            "split_core_tag": use_partition_tags,
            "target_tags": core_only_tags,
            "system_type": system_type,
            "surface_normal_axis": surface_normal_axis,
        }
        _add(
            "permutation",
            PermutationMutation(
                n_to_optimize,
                probability=0.4,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                **alloy_kw,
            ),
        )
        _add(
            "shell_swap",
            ShellSwapMutation(
                n_to_optimize,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                **alloy_kw,
            ),
        )

    def _register_cluster_shape_ops() -> None:
        def _flattening_kwargs(variant: str) -> dict[str, typing.Any]:
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                thickness_factor=flattening_thickness_factor,
                max_inner_attempts=flattening_max_inner_attempts,
                use_tags=(use_partition_tags and variant == "ads"),
                split_core_tag=split_core_for_ops,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        _append_partitioned_mutation(
            operators,
            name_map,
            base_name="flattening",
            mutation_cls=FlatteningMutation,
            use_partition_tags=use_partition_tags,
            ads_tags=ads_tags,
            include_ads_variant=(
                not freeze_adsorbate_internal_geometry and len(ads_tags) >= 2
            ),
            include_core_variant=not freeze_core_geometry,
            kwargs_for=_flattening_kwargs,
        )
        if not freeze_core_geometry:
            _add(
                "rotational",
                RotationalMutation(
                    blmin,
                    system_type=system_type,
                    n_top=n_to_optimize,
                    target_tags=core_only_tags,
                    use_tags=use_partition_tags,
                    rng=get_child_rng_or_none(rng),
                    max_inner_attempts=rotational_max_inner_attempts,
                    surface_normal_axis=surface_normal_axis,
                ),
            )
            if use_partition_tags or uses_surface(system_type):
                _add(
                    "mirror",
                    MirrorMutation(
                        blmin,
                        n_to_optimize,
                        reflect=True,
                        use_tags=use_partition_tags,
                        system_type=system_type,
                        target_tags=core_only_tags,
                        rng=get_child_rng_or_none(rng),
                        max_tries=mirror_max_tries,
                        surface_normal_axis=surface_normal_axis,
                    ),
                )

        anisotropic = AnisotropicRattleMutation(
            blmin,
            n_to_optimize,
            in_plane_strength=(
                "auto"
                if is_auto_sentinel(anisotropic_in_plane_strength)
                else float(anisotropic_in_plane_strength) * shared_move_scale
            ),
            normal_strength=(
                "auto"
                if is_auto_sentinel(anisotropic_normal_strength)
                else float(anisotropic_normal_strength) * shared_move_scale
            ),
            rattle_prop=min(0.5, 0.5 * shared_move_scale),
            use_tags=use_partition_tags,
            target_tags=ads_only_rattle_tags,
            system_type=system_type,
            surface_normal_axis=surface_normal_axis,
            rng=get_child_rng_or_none(rng),
        )
        anisotropic._move_scale = shared_move_scale  # type: ignore[attr-defined]
        _add("anisotropic_rattle", anisotropic)

        def _breathing_kwargs(variant: str) -> dict[str, typing.Any]:
            scale = (
                ads_move_scale
                if variant == "ads"
                else (core_move_scale if variant == "core" else shared_move_scale)
            )
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                scale_min=1.0 - (1.0 - breathing_scale_min) * scale,
                scale_max=1.0 + (breathing_scale_max - 1.0) * scale,
                max_inner_attempts=breathing_max_inner_attempts,
                use_tags=(use_partition_tags and variant == "ads"),
                split_core_tag=split_core_for_ops,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        _append_partitioned_mutation(
            operators,
            name_map,
            base_name="breathing",
            mutation_cls=BreathingMutation,
            use_partition_tags=use_partition_tags,
            ads_tags=ads_tags,
            include_ads_variant=(
                not freeze_adsorbate_internal_geometry and len(ads_tags) >= 2
            ),
            include_core_variant=not freeze_core_geometry,
            kwargs_for=_breathing_kwargs,
        )

    def _register_surface_ops() -> None:
        slide_max_disp = (
            max(10.0, default_max_displacement)
            if in_plane_slide_max_displacement is None
            else float(in_plane_slide_max_displacement)
        )

        def _slide_kwargs(variant: str) -> dict[str, typing.Any]:
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                use_tags=use_partition_tags,
                max_inner_attempts=in_plane_slide_max_inner_attempts,
                max_displacement=slide_max_disp,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        slab_target_ads = bool(
            (policy.slab_is_search_target or freeze_core_geometry)
            and use_partition_tags
            and ads_tags
        )
        _add(
            "in_plane_slide",
            InPlaneSlideMutation(
                **_slide_kwargs("ads" if slab_target_ads else "plain")
            ),
        )
        if use_partition_tags and not slab_target_ads:
            _add("in_plane_slide_core", InPlaneSlideMutation(**_slide_kwargs("core")))
            if ads_tags:
                _add("in_plane_slide_ads", InPlaneSlideMutation(**_slide_kwargs("ads")))
        if system_type != "surface":
            _add(
                "in_plane_rotate",
                InPlaneRotateMutation(
                    blmin,
                    n_to_optimize,
                    system_type=system_type,
                    surface_normal_axis=surface_normal_axis,
                    use_tags=use_partition_tags,
                    target_tags=ads_tags if slab_target_ads else None,
                    rng=get_child_rng_or_none(rng),
                ),
            )

    if include_cluster_shape_ops:
        _register_cluster_shape_ops()
    if uses_surface(system_type) and n_slab > 0:
        _register_surface_ops()

    if use_partition_tags and adsorbate_definition is not None:
        frag_kw: dict[str, typing.Any] = {
            "system_type": system_type,
            "adsorbate_definition": adsorbate_definition,
            "fragment_templates": adsorbate_fragment_template,
            "cluster_adsorbate_config": cluster_adsorbate_config,
            "surface_normal_axis": surface_normal_axis,
            "allow_cluster_fragmentation": allow_cluster_fragmentation,
        }
        _add(
            "fragment_reposition",
            FragmentRepositionMutation(
                blmin,
                n_to_optimize,
                rng=get_child_rng_or_none(rng),
                allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
                **frag_kw,
            ),
        )
        if (
            allow_adsorbate_surface_detachment
            and int(adsorbate_definition.n_core) > 0
            and ads_tags
            and n_slab > 0
            and uses_surface(system_type)
            and not policy.slab_is_search_target
        ):
            _add(
                "fragment_detach",
                FragmentDetachMutation(
                    blmin,
                    n_to_optimize,
                    rng=get_child_rng_or_none(rng),
                    allow_adsorbate_surface_detachment=True,
                    **frag_kw,
                ),
            )

    if system_type == "gas_cluster":
        sym_kw = _sym_kw(None)
        _add(
            "symmetry_fragment",
            SymmetryFragmentMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
        )
        _add(
            "symmetry_operator",
            SymmetryOperatorMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
        )

    for op in operators:
        op.connectivity_factor = resolved_cf
        if split_core_for_ops and hasattr(op, "split_core_tag"):
            op.split_core_tag = True

    stamp_operator_symmetry(
        operators,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=resolved_cf,
    )

    return operators, name_map


def reseed_mutation_operator_rngs(
    operators: list,
    rng: np.random.Generator,
) -> None:
    """Assign fresh child RNGs to mutation operators in deterministic list order."""
    for op in operators:
        op.rng = create_child_rng(rng)


def apply_adaptive_operator_params(
    operators_list: list,
    name_map: dict[str, int],
    adaptive_config: dict,
) -> None:
    """Mutate rattle/permutation operator params from ``adaptive_config``."""
    if "rattle" in name_map:
        rattle_op = operators_list[name_map["rattle"]]
        scale = float(getattr(rattle_op, "_move_scale", 1.0))
        raw_strength = float(adaptive_config["rattle_strength"])
        raw_prop = float(adaptive_config["rattle_prop"])
        if isinstance(rattle_op, SymmetricCoreMutation):
            rattle_op.move_strength = raw_strength * scale
            rattle_op.move_frac = min(raw_prop, raw_prop * scale)
        else:
            rattle_op.rattle_strength = raw_strength * scale
            rattle_op.rattle_prop = min(raw_prop, raw_prop * scale)

    if "anisotropic_rattle" in name_map:
        anisotropic_op = operators_list[name_map["anisotropic_rattle"]]
        scale = float(getattr(anisotropic_op, "_move_scale", 1.0))
        if "anisotropic_in_plane_strength" in adaptive_config:
            anisotropic_op.in_plane_strength = (
                float(adaptive_config["anisotropic_in_plane_strength"]) * scale
            )
        if "anisotropic_normal_strength" in adaptive_config:
            anisotropic_op.normal_strength = (
                float(adaptive_config["anisotropic_normal_strength"]) * scale
            )
        if "anisotropic_rattle_prop" in adaptive_config:
            raw_aniso_prop = float(adaptive_config["anisotropic_rattle_prop"])
            anisotropic_op.rattle_prop = min(raw_aniso_prop, raw_aniso_prop * scale)

    if "permutation" in name_map and "permutation_probability" in adaptive_config:
        operators_list[name_map["permutation"]].probability = float(
            adaptive_config["permutation_probability"]
        )


def compute_mutation_weights(
    operators_list: list,
    name_map: dict[str, int],
    adaptive_config: dict,
) -> list[float]:
    """Normalized (and credit-scaled) selector weights for ``operators_list``."""
    operator_weights = adaptive_config["operator_weights"]
    unmatched = unmatched_operator_weight_keys(operator_weights, name_map)
    if unmatched:
        logger.warning(
            "Adaptive operator weights reference unregistered operators; "
            "these keys carry no selector mass: %s",
            unmatched,
        )
    index_to_name = {idx: name for name, idx in name_map.items()}

    core_frac = adaptive_config.get("partition_core_fraction")
    ads_frac = adaptive_config.get("partition_ads_fraction")
    weights: list[float] = []
    for i in range(len(operators_list)):
        name = index_to_name.get(i)
        weights.append(
            _effective_operator_weight(
                name,
                operator_weights,
                name_map,
                core_fraction=float(core_frac) if core_frac is not None else None,
                ads_fraction=float(ads_frac) if ads_frac is not None else None,
            )
        )

    s = float(sum(weights))
    if s > 0.0:
        weights = [w / s for w in weights]
        return scale_weights_by_operator_credit(
            weights,
            [index_to_name.get(i) for i in range(len(operators_list))],
            adaptive_config.get("operator_credit"),
        )
    if weights:
        logger.warning(
            "All operator weights are non-positive; falling back to uniform "
            "selection over %d operators",
            len(weights),
        )
        return [1.0 / len(weights)] * len(weights)
    return weights


def _selector_weights(selector: OperationSelector) -> np.ndarray:
    rho = np.asarray(selector.rho, dtype=float)
    if len(rho) == 0:
        return rho
    previous = np.concatenate(([0.0], rho[:-1]))
    return rho - previous


def _mutation_draw_probabilities(weights: np.ndarray) -> np.ndarray:
    """``0.8 * weight + 0.2 / n_active`` on positive-weight ops; zero-weight ops stay 0."""
    values = np.asarray(weights, dtype=float)
    n_ops = len(values)
    if n_ops == 0:
        return values
    active = values > 0.0
    n_active = int(np.sum(active))
    if n_active == 0:
        return np.full(n_ops, 1.0 / n_ops)
    probs = np.zeros(n_ops, dtype=float)
    active_vals = values[active]
    probs[active] = 0.8 * (active_vals / float(np.sum(active_vals))) + 0.2 / n_active
    return probs


def _post_process_ga_mutant(
    operator: typing.Any,
    parent: Atoms,
    mutant: Atoms | None,
) -> Atoms | None:
    """Apply symmetry preservation, identity check, and post-symmetry connectivity guard."""
    if mutant is None:
        return None
    mutant.info.pop(_CONNECTIVITY_CHECKED_KEY, None)
    return validate_mutant_symmetry_and_connectivity(
        operator,
        parent,
        mutant,
        connectivity_prechecked=True,
        require_exact_symmetry=True,
    )


def draw_successful_mutation(
    selector: OperationSelector,
    atoms: Atoms,
    index_to_name: dict[int, str],
    *,
    max_tries: int = 3,
) -> tuple[Atoms | None, list[str]]:
    """Try up to ``max_tries`` operators, sampled without replacement."""
    tried_names: list[str] = []
    n_ops = len(selector.oplist)
    weights = _selector_weights(selector)
    if n_ops == 0 or len(weights) == 0 or float(np.sum(weights)) <= 0.0:
        return None, tried_names
    probabilities = _mutation_draw_probabilities(weights)
    remaining = [i for i in range(n_ops) if probabilities[i] > 0.0]
    while remaining and len(tried_names) < max_tries:
        draw_weights = probabilities[remaining]
        total_rem = float(np.sum(draw_weights))
        if total_rem <= 0.0:
            break
        picked = int(selector.rng.choice(len(remaining), p=draw_weights / total_rem))
        chosen = remaining.pop(picked)
        name = index_to_name[chosen]
        operator = selector.oplist[chosen]
        tried_names.append(name)
        mutant = _post_process_ga_mutant(operator, atoms, operator.mutate(atoms))
        if mutant is not None:
            return mutant, tried_names
    return None, tried_names


def apply_unary_exploration(
    operators: list,
    name_map: dict[str, int],
    atoms: Atoms,
    rng: Generator,
) -> tuple[Atoms | None, list[str]]:
    """One large unary move: a twist of the cluster, or a kick of a few atoms."""
    tried_names: list[str] = []
    order = ("rotational", "rattle") if rng.random() < 0.5 else ("rattle", "rotational")
    for name in order:
        if name not in name_map:
            continue
        operator = operators[name_map[name]]
        raw_mutant = (
            operator.mutate_few_atom_kick(atoms)
            if name == "rattle"
            else operator.mutate_twist(atoms)
        )
        tried_names.append(name)
        mutant = _post_process_ga_mutant(operator, atoms, raw_mutant)
        if mutant is not None:
            return mutant, tried_names
    return None, tried_names
