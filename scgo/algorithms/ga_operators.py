"""GA pairing/mutation operator factories, adaptive weight resolution, and draw helpers."""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OperationSelector
from ase_ga.utilities import get_all_atom_types
from numpy.random import Generator

from scgo.algorithms.partition_metadata import core_adsorbate_partition_details
from scgo.algorithms.search_context import resolve_exact_point_group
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
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    get_system_policy,
    uses_surface,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.logging import get_logger
from scgo.utils.mutation_weights import (
    core_composition_for_operators,
    scale_weights_by_operator_credit,
)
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
    pg = resolve_exact_point_group(system_type, target_point_group)
    n_slab_sym = (
        len(slab_atoms) if slab_atoms is not None and uses_surface(system_type) else 0
    )
    base_sym_kw: dict[str, typing.Any] = {
        "system_type": system_type,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
        "n_core": n_core_sym,
        "adsorbate_definition": adsorbate_definition,
        "connectivity_factor": resolved_cf,
    }
    if pg is not None:
        exact_sym_kw = {**base_sym_kw, "target_point_group": pg, "n_slab": 0}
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
        part = core_adsorbate_partition_details(
            system_type,
            composition,
            adsorbate_definition,
            allow_empty_core=get_system_policy(system_type).has_adsorbate,
        )
        use_partition_tags = part is not None
        if part is not None and (
            system_type == "surface_adsorbate" or freeze_core_geometry
        ):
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
                None if is_multimetallic_slab_ads else (ads_tags if ads_tags else None)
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
    stamp_pairing_symmetry(
        pairing,
        target_point_group=target_point_group,
        n_slab=n_slab_sym,
        **base_sym_kw,
    )
    if freeze_core_geometry:
        return pairing
    fragment = SymmetryFragmentPairing(
        target_point_group=None,
        n_slab=n_slab_sym,
        rng=get_child_rng_or_none(rng),
        **base_sym_kw,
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
        if root_k != "in_plane_slide":
            if vname.endswith("_core") and core_fraction is not None:
                return float(core_fraction)
            if vname.endswith("_ads") and ads_fraction is not None:
                return float(ads_fraction)
        return default_f

    if name in operator_weights:
        allocated = float(operator_weights[name])
        peers = [
            n
            for n in name_map
            if n in OPERATOR_PARTITION_SPECS and OPERATOR_PARTITION_SPECS[n][0] == name
        ]
        if not peers:
            return allocated
        active = _UNSCOPED_PARTITION_FRACTION + sum(_variant_frac(n) for n in peers)
        return allocated * (_UNSCOPED_PARTITION_FRACTION / active)

    spec = OPERATOR_PARTITION_SPECS.get(name)
    if spec is None or spec[0] not in operator_weights or name not in name_map:
        return 0.0
    root = spec[0]
    peers = [
        n
        for n in name_map
        if n in OPERATOR_PARTITION_SPECS and OPERATOR_PARTITION_SPECS[n][0] == root
    ]
    allocated = float(operator_weights[root])
    active = sum(_variant_frac(n) for n in peers) + (
        _UNSCOPED_PARTITION_FRACTION if root in name_map else 0.0
    )
    return (
        allocated * (_variant_frac(name) / active)
        if active > 0.0
        else allocated / len(peers)
    )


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


def _scale_auto_strength(value: float | str, scale: float) -> float | str:
    return "auto" if is_auto_sentinel(value) else float(value) * scale


@dataclass(slots=True)
class _MutationRegistrar:
    """Shared registration state and kwargs builder for mutation operators."""

    blmin: dict
    n_top: int
    rng: np.random.Generator | None
    system_type: SystemType
    surface_normal_axis: int
    use_tags: bool
    split_core_tag: bool
    ads_tags: list[int]
    ads_move_scale: float
    shared_move_scale: float
    freeze_core: bool
    freeze_ads: bool
    slab_is_search_target: bool
    operators: list[typing.Any] = field(default_factory=list)
    name_map: dict[str, int] = field(default_factory=dict)

    def register(
        self,
        name: str,
        op_cls: type[typing.Any],
        **extra: typing.Any,
    ) -> None:
        kw: dict[str, typing.Any] = {
            "blmin": self.blmin,
            "n_top": self.n_top,
            "system_type": self.system_type,
            "surface_normal_axis": self.surface_normal_axis,
            "use_tags": self.use_tags,
            "split_core_tag": self.split_core_tag,
            **extra,
            "rng": get_child_rng_or_none(self.rng),
        }
        self.operators.append(op_cls(**kw))
        self.name_map[name] = len(self.operators) - 1

    def register_raw(
        self,
        name: str,
        op_cls: type[typing.Any],
        **kw: typing.Any,
    ) -> None:
        self.operators.append(op_cls(**kw, rng=get_child_rng_or_none(self.rng)))
        self.name_map[name] = len(self.operators) - 1

    def register_partitioned(
        self,
        base_name: str,
        op_cls: type[typing.Any],
        *,
        include_core: bool,
        include_ads: bool,
        variant_kw: typing.Callable[[str], dict[str, typing.Any]],
    ) -> None:
        """Register a mutation as plain or ``_core`` / ``_ads`` partition variants."""
        if not self.use_tags:
            self.register(base_name, op_cls, **variant_kw("plain"))
            return
        if include_core:
            self.register(
                f"{base_name}_core", op_cls, target_tags=[0], **variant_kw("core")
            )
        if include_ads and self.ads_tags:
            self.register(
                f"{base_name}_ads",
                op_cls,
                target_tags=self.ads_tags,
                **variant_kw("ads"),
            )


def _register_cluster_shape_ops(
    reg: _MutationRegistrar,
    shape_params: dict[str, typing.Any],
) -> None:
    core_only_tags = [0] if reg.use_tags else None
    ads_only_rattle_tags = reg.ads_tags if (reg.freeze_core and reg.ads_tags) else None
    include_ads = not reg.freeze_ads and len(reg.ads_tags) >= 2
    reg.register_partitioned(
        "flattening",
        FlatteningMutation,
        include_core=not reg.freeze_core,
        include_ads=include_ads,
        variant_kw=lambda v: {
            "thickness_factor": shape_params["flattening_thickness_factor"],
            "max_inner_attempts": shape_params["flattening_max_inner_attempts"],
            "use_tags": reg.use_tags and v == "ads",
        },
    )
    if not reg.freeze_core:
        reg.register(
            "rotational",
            RotationalMutation,
            target_tags=core_only_tags,
            max_inner_attempts=shape_params["rotational_max_inner_attempts"],
        )
        if reg.use_tags or uses_surface(reg.system_type):
            reg.register(
                "mirror",
                MirrorMutation,
                reflect=True,
                target_tags=core_only_tags,
                max_tries=shape_params["mirror_max_tries"],
            )
    reg.register(
        "anisotropic_rattle",
        AnisotropicRattleMutation,
        in_plane_strength=_scale_auto_strength(
            shape_params["anisotropic_in_plane_strength"], reg.shared_move_scale
        ),
        normal_strength=_scale_auto_strength(
            shape_params["anisotropic_normal_strength"], reg.shared_move_scale
        ),
        rattle_prop=min(0.5, 0.5 * reg.shared_move_scale),
        target_tags=ads_only_rattle_tags,
        move_scale=reg.shared_move_scale,
    )

    def _breathing_kw(variant: str) -> dict[str, typing.Any]:
        scale = reg.ads_move_scale if variant == "ads" else reg.shared_move_scale
        return {
            "scale_min": 1.0 - (1.0 - shape_params["breathing_scale_min"]) * scale,
            "scale_max": 1.0 + (shape_params["breathing_scale_max"] - 1.0) * scale,
            "max_inner_attempts": shape_params["breathing_max_inner_attempts"],
            "use_tags": reg.use_tags and variant == "ads",
        }

    reg.register_partitioned(
        "breathing",
        BreathingMutation,
        include_core=not reg.freeze_core,
        include_ads=include_ads,
        variant_kw=_breathing_kw,
    )


def _register_surface_ops(
    reg: _MutationRegistrar,
    *,
    in_plane_slide_max_inner_attempts: int,
    in_plane_slide_max_displacement: float | None,
) -> None:
    avg_blmin = float(np.mean(list(reg.blmin.values()))) if reg.blmin else 1.0
    default_max_disp = 3.0 * (reg.n_top ** (1.0 / 3.0) * avg_blmin)
    slide_kw = {
        "max_inner_attempts": in_plane_slide_max_inner_attempts,
        "max_displacement": (
            max(10.0, default_max_disp)
            if in_plane_slide_max_displacement is None
            else float(in_plane_slide_max_displacement)
        ),
    }
    slab_target_ads = bool(
        (reg.slab_is_search_target or reg.freeze_core) and reg.use_tags and reg.ads_tags
    )
    reg.register(
        "in_plane_slide",
        InPlaneSlideMutation,
        target_tags=reg.ads_tags if slab_target_ads else None,
        **slide_kw,
    )
    if reg.use_tags and not slab_target_ads:
        reg.register(
            "in_plane_slide_core", InPlaneSlideMutation, target_tags=[0], **slide_kw
        )
        if reg.ads_tags:
            reg.register(
                "in_plane_slide_ads",
                InPlaneSlideMutation,
                target_tags=reg.ads_tags,
                **slide_kw,
            )
    if reg.system_type != "surface":
        reg.register(
            "in_plane_rotate",
            InPlaneRotateMutation,
            target_tags=reg.ads_tags if slab_target_ads else None,
        )


def _register_fragment_and_symmetry_ops(
    reg: _MutationRegistrar,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
    adsorbate_fragment_template: AdsorbateFragmentInput | None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    allow_cluster_fragmentation: bool,
    allow_adsorbate_surface_detachment: bool,
    base_sym_kw: dict[str, typing.Any],
) -> None:
    if reg.use_tags and adsorbate_definition is not None:
        frag_kw: dict[str, typing.Any] = {
            "blmin": reg.blmin,
            "n_top": reg.n_top,
            "system_type": reg.system_type,
            "adsorbate_definition": adsorbate_definition,
            "fragment_templates": adsorbate_fragment_template,
            "cluster_adsorbate_config": cluster_adsorbate_config,
            "surface_normal_axis": reg.surface_normal_axis,
            "allow_cluster_fragmentation": allow_cluster_fragmentation,
        }
        reg.register_raw(
            "fragment_reposition",
            FragmentRepositionMutation,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
            **frag_kw,
        )
        if (
            allow_adsorbate_surface_detachment
            and int(adsorbate_definition.n_core) > 0
            and reg.ads_tags
            and n_slab > 0
            and uses_surface(reg.system_type)
            and not reg.slab_is_search_target
        ):
            reg.register_raw(
                "fragment_detach",
                FragmentDetachMutation,
                allow_adsorbate_surface_detachment=True,
                **frag_kw,
            )
    if reg.system_type == "gas_cluster":
        sym_kw = {**base_sym_kw, "target_point_group": None}
        reg.register_raw("symmetry_fragment", SymmetryFragmentMutation, **sym_kw)
        reg.register_raw("symmetry_operator", SymmetryOperatorMutation, **sym_kw)


def _resolve_mutation_partition(
    composition: list[str],
    system_type: SystemType,
    policy: typing.Any,
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple[bool, list[int], float, float]:
    partition_composition = list(composition)
    if policy.slab_is_search_target and policy.has_adsorbate and adsorbate_definition:
        partition_composition = [
            *map(str, adsorbate_definition.core_symbols),
            *map(str, adsorbate_definition.adsorbate_symbols),
        ]
    part = core_adsorbate_partition_details(
        system_type,
        partition_composition,
        adsorbate_definition,
        allow_empty_core=policy.has_adsorbate,
    )
    use_tags = part is not None
    ads_tags = list(range(1, len(part[1]) + 1)) if part is not None else []
    ads_move_scale = (
        policy.adsorbate_move_scale if policy.constrain_adsorbate_moves else 1.0
    )
    return use_tags, ads_tags, ads_move_scale, (1.0 if use_tags else ads_move_scale)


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
    policy = get_system_policy(system_type)
    use_partition_tags, ads_tags, ads_move_scale, shared_move_scale = (
        _resolve_mutation_partition(
            composition, system_type, policy, adsorbate_definition
        )
    )
    resolved_cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    base_sym_kw: dict[str, typing.Any] = {
        "system_type": system_type,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
        "n_slab": int(n_slab or 0),
        "n_core": (
            int(adsorbate_definition.n_core)
            if adsorbate_definition is not None
            else None
        ),
        "adsorbate_definition": adsorbate_definition,
        "connectivity_factor": resolved_cf,
    }
    exact_pg = resolve_exact_point_group(system_type, target_point_group)
    if exact_pg is not None:
        sym_kw = {**base_sym_kw, "target_point_group": exact_pg}
        exact_ops: list[typing.Any] = [
            SymmetricCoreMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
            SymmetryFragmentMutation(**sym_kw, rng=get_child_rng_or_none(rng)),
        ]
        if allow_cluster_fragmentation:
            for op in exact_ops:
                op.allow_disconnected_mobile = True
        return exact_ops, {"rattle": 0, "symmetry_fragment": 1}

    reg = _MutationRegistrar(
        blmin=blmin,
        n_top=n_to_optimize,
        rng=rng,
        system_type=system_type,
        surface_normal_axis=surface_normal_axis,
        use_tags=use_partition_tags,
        split_core_tag=bool(use_partition_tags and not freeze_core_geometry),
        ads_tags=ads_tags,
        ads_move_scale=ads_move_scale,
        shared_move_scale=shared_move_scale,
        freeze_core=freeze_core_geometry,
        freeze_ads=freeze_adsorbate_internal_geometry,
        slab_is_search_target=policy.slab_is_search_target,
    )
    core_only_tags = [0] if use_partition_tags else None
    ads_only_rattle_tags = ads_tags if (freeze_core_geometry and ads_tags) else None

    reg.register(
        "rattle",
        RattleMutation,
        rattle_strength=_scale_auto_strength(rattle_strength, shared_move_scale),
        rattle_prop=min(0.4, 0.4 * shared_move_scale),
        target_tags=ads_only_rattle_tags,
        move_scale=shared_move_scale,
    )
    core_comp = core_composition_for_operators(
        composition,
        policy.has_adsorbate,
        adsorbate_definition,
        slab_is_search_target=policy.slab_is_search_target,
    )
    if len(set(core_comp)) > 1 and not freeze_core_geometry:
        alloy_kw = {
            "test_dist_to_slab": uses_surface(system_type),
            "target_tags": core_only_tags,
        }
        reg.register("permutation", PermutationMutation, probability=0.4, **alloy_kw)
        reg.register("shell_swap", ShellSwapMutation, **alloy_kw)

    if not policy.slab_is_search_target:
        _register_cluster_shape_ops(
            reg,
            {
                "flattening_thickness_factor": flattening_thickness_factor,
                "flattening_max_inner_attempts": flattening_max_inner_attempts,
                "rotational_max_inner_attempts": rotational_max_inner_attempts,
                "mirror_max_tries": mirror_max_tries,
                "anisotropic_in_plane_strength": anisotropic_in_plane_strength,
                "anisotropic_normal_strength": anisotropic_normal_strength,
                "breathing_scale_min": breathing_scale_min,
                "breathing_scale_max": breathing_scale_max,
                "breathing_max_inner_attempts": breathing_max_inner_attempts,
            },
        )
    if uses_surface(system_type) and n_slab > 0:
        _register_surface_ops(
            reg,
            in_plane_slide_max_inner_attempts=in_plane_slide_max_inner_attempts,
            in_plane_slide_max_displacement=in_plane_slide_max_displacement,
        )
    _register_fragment_and_symmetry_ops(
        reg,
        n_slab=n_slab,
        adsorbate_definition=adsorbate_definition,
        adsorbate_fragment_template=adsorbate_fragment_template,
        cluster_adsorbate_config=cluster_adsorbate_config,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        base_sym_kw=base_sym_kw,
    )

    for op in reg.operators:
        op.connectivity_factor = resolved_cf
        if allow_cluster_fragmentation:
            op.allow_disconnected_mobile = True

    stamp_operator_symmetry(
        reg.operators, target_point_group=target_point_group, **base_sym_kw
    )
    return reg.operators, reg.name_map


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
        scale = float(getattr(rattle_op, "move_scale", 1.0))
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
        scale = float(getattr(anisotropic_op, "move_scale", 1.0))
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
    probs = np.zeros_like(values, dtype=float)
    active = values > 0.0
    n_active = int(np.sum(active))
    if n_active > 0:
        active_vals = values[active]
        probs[active] = (
            0.8 * (active_vals / float(np.sum(active_vals))) + 0.2 / n_active
        )
    return probs


def _post_process_ga_mutant(
    operator: typing.Any,
    parent: Atoms,
    mutant: Atoms | None,
) -> Atoms | None:
    """Apply symmetry preservation, identity check, and post-symmetry connectivity guard."""
    if mutant is None:
        return None
    connectivity_prechecked = bool(mutant.info.pop(_CONNECTIVITY_CHECKED_KEY, False))
    return validate_mutant_symmetry_and_connectivity(
        operator,
        parent,
        mutant,
        connectivity_prechecked=connectivity_prechecked,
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
