"""Symmetry-preserving hooks for genetic operators and basin hopping."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any, ClassVar

from ase import Atoms
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.child_geometry import exact_operator_child_ok
from scgo.symmetry.metadata import (
    SYMMETRY_TAG_KEYS,
    TAG_POINT_GROUP,
    TAG_POINT_GROUP_BROKEN,
    TAG_POINT_GROUP_ORDER,
    apply_symmetry_tags,
    is_symmetry_broken,
    read_symmetry_tags,
)
from scgo.symmetry.policy import (
    INFINITE_POINT_GROUPS,
    contains_required_point_group,
    enforce_exact_symmetry,
    normalize_point_group,
    point_group_applies,
    resolve_active_point_group,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.policy import SystemType
from scgo.utils.logging import get_logger
from scgo.utils.rng_helpers import ensure_rng_or_create

logger = get_logger(__name__)

if TYPE_CHECKING:
    from scgo.system_types.connectivity_factor import (
        ConnectivityFactorInput,
        NormalizedConnectivityFactor,
    )


def operator_symmetry_active(
    *,
    system_type: SystemType | None,
    target_point_group: str | None,
    atoms: Atoms | None = None,
) -> bool:
    """True when moves should preserve core point-group symmetry.

    Exact bare-gas searches ignore ``point_group_broken`` so a stale tag cannot
    switch the walk onto unconstrained Cartesian kicks. Soft surface/adsorbate
    modes still treat a broken tag as inactive.
    """
    if system_type is None or not point_group_applies(system_type):
        return False
    if resolve_active_point_group(target_point_group) is None:
        return False
    if enforce_exact_symmetry(system_type):
        return True
    return not (atoms is not None and is_symmetry_broken(atoms))


def stamp_pairing_symmetry(
    pairing: object,
    *,
    system_type: SystemType,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> None:
    """Stamp a pairing operator (and any nested inner operators) with symmetry context."""
    ops: list[object] = []
    seen_ids: set[int] = set()
    queue: deque[object] = deque([pairing])
    while queue:
        cur = queue.popleft()
        if id(cur) in seen_ids:
            continue
        seen_ids.add(id(cur))
        ops.append(cur)
        for attr in ("primary", "secondary", "fragment", "structural"):
            inner = getattr(cur, attr, None)
            if inner is not None and id(inner) not in seen_ids:
                queue.append(inner)
    stamp_operator_symmetry(
        ops,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=connectivity_factor,
    )


def bh_uses_representative_moves(
    *,
    system_type: SystemType | None,
    target_point_group: str | None,
    atoms: Atoms | None,
) -> bool:
    """True when BH should displace AU representatives (exact gas + target)."""
    _ = atoms
    if system_type is None or not enforce_exact_symmetry(system_type):
        return False
    return resolve_active_point_group(target_point_group) is not None


def _normalized_target_point_group(
    target_point_group: str | None, *, require: bool = False
) -> str | None:
    resolved = resolve_active_point_group(target_point_group)
    if require and resolved is None:
        raise SCGOValidationError(
            "A non-trivial target_point_group (not None or 'C1') is required."
        )
    return resolved


def _apply_symmetry_attrs(
    obj: Any,
    *,
    system_type: SystemType,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    require_point_group: bool = False,
) -> None:
    obj.symmetry_system_type = system_type
    obj.target_point_group = _normalized_target_point_group(
        target_point_group, require=require_point_group
    )
    obj.symmetry_tol = float(symmetry_tol)
    obj.symmetry_rmsd_max = float(symmetry_rmsd_max)
    obj.symmetry_n_slab = int(n_slab)
    obj.symmetry_n_core = n_core
    obj.symmetry_adsorbate_definition = adsorbate_definition
    if connectivity_factor is not None or not hasattr(obj, "connectivity_factor"):
        obj.connectivity_factor = connectivity_factor


def stamp_operator_symmetry(
    operators: list,
    *,
    system_type: SystemType,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> None:
    """Attach symmetry context used by mutation post-hooks."""
    normalized_pg = _normalized_target_point_group(target_point_group)
    for op in operators:
        _apply_symmetry_attrs(
            op,
            system_type=system_type,
            target_point_group=normalized_pg,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            connectivity_factor=connectivity_factor,
        )


def _symmetry_context_from_creator(
    creator: object | None,
    *,
    system_type: SystemType | None,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple:
    if creator is None:
        return (
            system_type,
            target_point_group,
            symmetry_tol,
            symmetry_rmsd_max,
            n_slab,
            n_core,
            adsorbate_definition,
        )
    return (
        getattr(creator, "symmetry_system_type", system_type),
        getattr(creator, "target_point_group", target_point_group),
        float(getattr(creator, "symmetry_tol", symmetry_tol)),
        float(getattr(creator, "symmetry_rmsd_max", symmetry_rmsd_max)),
        int(getattr(creator, "symmetry_n_slab", n_slab)),
        getattr(creator, "symmetry_n_core", n_core),
        getattr(creator, "symmetry_adsorbate_definition", adsorbate_definition),
    )


def _finish_individual(
    creator: object,
    child: Atoms | None,
    parents: list[Atoms],
    desc: str,
    *,
    already_preserved: bool = False,
) -> tuple[Atoms | None, str]:
    """Preserve symmetry, strip stale parent tags, record parent confids, return ``(child, desc)``."""
    if child is None:
        return None, desc
    from scgo.ase_ga_patches.mutations._operator_base import (
        _EPHEMERAL_PARENT_INFO_KEYS,
    )

    detached = child.copy() if any(child is p for p in parents) else child
    detached.calc = None
    for key in _EPHEMERAL_PARENT_INFO_KEYS:
        detached.info.pop(key, None)
    prev_kvp = detached.info.get("key_value_pairs")
    detached.info["key_value_pairs"] = {"extinct": 0}
    detached.info["data"] = {}
    if already_preserved:
        # Copy only symmetry tag keys stamped by the caller; never inherit
        # parent raw_score, relaxed, final_unique_minimum, origin, or confid.
        if isinstance(prev_kvp, dict):
            for tag_key in SYMMETRY_TAG_KEYS:
                if tag_key in prev_kvp:
                    detached.info["key_value_pairs"][tag_key] = prev_kvp[tag_key]
        preserved: Atoms | None = detached
    else:
        # Preserve broken-symmetry marker before calling preserve_mutant_symmetry
        # so soft-mode operators honor an already-broken parent state.
        if isinstance(prev_kvp, dict) and TAG_POINT_GROUP_BROKEN in prev_kvp:
            detached.info["key_value_pairs"][TAG_POINT_GROUP_BROKEN] = prev_kvp[
                TAG_POINT_GROUP_BROKEN
            ]
        preserved = preserve_mutant_symmetry(detached, creator=creator)
    if preserved is None:
        return None, desc
    preserved.calc = None
    origin = getattr(creator, "descriptor", None)
    if isinstance(origin, str) and origin:
        preserved.info.setdefault("key_value_pairs", {})
        preserved.info["key_value_pairs"]["origin"] = origin
    if parents:
        parent_ids = [
            p.info["confid"] for p in parents if p.info.get("confid") is not None
        ]
        if parent_ids:
            preserved.info.setdefault("data", {})
            preserved.info["data"]["parents"] = parent_ids
    return preserved, desc


def preserve_mutant_symmetry(
    mutant: Atoms | None,
    *,
    system_type: SystemType | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    creator: object | None = None,
) -> Atoms | None:
    """Re-symmetrize (exact gas) or refresh tags (soft path) after a move."""
    if mutant is None:
        return None
    (
        st,
        tgt,
        tol,
        rmsd_max,
        n_slab_i,
        n_core_i,
        ads_def,
    ) = _symmetry_context_from_creator(
        creator,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    tgt = resolve_active_point_group(tgt)
    if (
        st is None
        or tgt is None
        or not operator_symmetry_active(
            system_type=st, target_point_group=tgt, atoms=mutant
        )
    ):
        return mutant

    if not enforce_exact_symmetry(st):
        from scgo.symmetry.analyze import analyze_cluster_symmetry

        try:
            sym = analyze_cluster_symmetry(
                mutant,
                n_slab=n_slab_i,
                n_core=n_core_i,
                adsorbate_definition=ads_def,
                tol=tol,
            )
        except SCGOValidationError:
            # Unanalyzed cores are not accepted as soft-broken mutants.
            return None
        broken = not contains_required_point_group(
            sym.point_group, tgt, detected_subgroups=sym.subgroups
        )
        apply_symmetry_tags(mutant, sym, target_point_group=tgt, broken=broken)
        return mutant

    from scgo.symmetry.representatives import symmetrize_or_tag_core

    # ``point_group=None`` would lock onto post-move C1 and drop ``tgt``.
    return symmetrize_or_tag_core(
        mutant,
        point_group=tgt,
        n_slab=n_slab_i,
        n_core=n_core_i,
        adsorbate_definition=ads_def,
        tol=tol,
        rmsd_max=rmsd_max,
    )


class _SymmetryOperatorBase:
    """Common symmetry context binding and kwarg forwarding for symmetry operators."""

    descriptor: ClassVar[str]
    _require_point_group: ClassVar[bool] = False

    symmetry_system_type: SystemType
    target_point_group: str | None
    symmetry_tol: float
    symmetry_rmsd_max: float
    symmetry_n_slab: int
    symmetry_n_core: int | None
    symmetry_adsorbate_definition: AdsorbateDefinition | None
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor | None
    rng: Generator
    last_attempt_count: int

    def __init__(
        self,
        *,
        system_type: SystemType,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        n_slab: int = 0,
        n_core: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
        rng: Generator | None = None,
        connectivity_factor: ConnectivityFactorInput
        | NormalizedConnectivityFactor
        | None = None,
    ) -> None:
        _apply_symmetry_attrs(
            self,
            system_type=system_type,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            connectivity_factor=connectivity_factor,
            require_point_group=self._require_point_group,
        )
        if rng is None:
            logger.warning(
                "%s constructed without rng; using unseeded default_rng() (non-reproducible).",
                type(self).__name__,
            )
        self.rng = ensure_rng_or_create(rng)
        self.last_attempt_count = 0

    def _core_symmetry_kwargs(
        self,
        *,
        include_rmsd: bool = False,
        include_cf: bool = False,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "point_group": self.target_point_group,
            "n_slab": self.symmetry_n_slab,
            "n_core": self.symmetry_n_core,
            "adsorbate_definition": self.symmetry_adsorbate_definition,
            "tol": self.symmetry_tol,
        }
        if include_rmsd:
            kw["rmsd_max"] = self.symmetry_rmsd_max
        if include_cf:
            kw["connectivity_factor"] = self.connectivity_factor
        return kw


class _UnarySymmetryMutation(_SymmetryOperatorBase):
    """Shared unary mutation lifecycle for symmetry-aware core mutations."""

    min_inputs: int = 1
    _already_preserved: ClassVar[bool] = True
    _gate_exact_child: ClassVar[bool] = False

    def _mutation_desc(self) -> str:
        raise NotImplementedError

    def mutate(self, atoms: Atoms) -> Atoms | None:
        raise NotImplementedError

    def get_new_individual(self, parents):
        desc = self._mutation_desc()
        if len(parents) < 1:
            return None, self.descriptor
        child, desc = _finish_individual(
            self,
            self.mutate(parents[0]),
            parents[:1],
            desc,
            already_preserved=self._already_preserved,
        )
        if self._gate_exact_child and (
            child is None or not exact_operator_child_ok(self, child)
        ):
            return None, desc
        return child, desc


class SymmetricCoreMutation(_UnarySymmetryMutation):
    """Exact-gas unary mutation: displace AU sites along free axes only."""

    descriptor = "SymmetricCoreMutation"
    _require_point_group = True
    _already_preserved = False
    _gate_exact_child = True

    def __init__(
        self,
        *,
        system_type: SystemType,
        target_point_group: str,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        n_slab: int = 0,
        n_core: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
        rng: Generator | None = None,
        move_strength: float = 0.25,
        move_frac: float = 0.75,
        connectivity_factor: ConnectivityFactorInput
        | NormalizedConnectivityFactor
        | None = None,
    ) -> None:
        super().__init__(
            system_type=system_type,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            rng=rng,
            connectivity_factor=connectivity_factor,
        )
        self.move_strength = float(move_strength)
        self.move_frac = float(move_frac)

    def _displace(self, atoms: Atoms, *, strength: float, move_frac: float):
        from scgo.symmetry.representatives import (
            displace_core_representatives_along_free_axes,
        )

        return displace_core_representatives_along_free_axes(
            atoms,
            self.rng,
            strength=strength,
            move_frac=move_frac,
            **self._core_symmetry_kwargs(),
        )

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 1
        return self._displace(
            atoms, strength=self.move_strength, move_frac=self.move_frac
        )

    def mutate_few_atom_kick(self, atoms: Atoms) -> Atoms | None:
        """Stronger AU kick used by unary exploration bursts."""
        self.last_attempt_count = 1
        return self._displace(
            atoms,
            strength=max(self.move_strength * 1.8, 0.35),
            move_frac=min(1.0, self.move_frac + 0.2),
        )

    def _mutation_desc(self) -> str:
        return f"mutation: symmetric_au {self.target_point_group}"


class SymmetricCorePairing(_SymmetryOperatorBase):
    """Exact-gas pairing: AU (or axial) blend of two parents; no unary fallback."""

    descriptor = "SymmetricCorePairing"
    _require_point_group = True

    def get_new_individual(self, parents):
        if len(parents) < 2 or self.target_point_group is None:
            return None, self.descriptor
        from scgo.symmetry.representatives import blend_core_representatives

        child, n_tried = blend_core_representatives(
            parents[0],
            parents[1],
            self.rng,
            **self._core_symmetry_kwargs(include_rmsd=True, include_cf=True),
        )
        self.last_attempt_count = int(n_tried)
        return _finish_individual(
            self,
            child,
            parents[:2],
            f"pairing: symmetric_au {self.target_point_group}",
            already_preserved=True,
        )


class SymmetryFragmentPairing(_SymmetryOperatorBase):
    """Binary crossover that exchanges asymmetric-unit sites between parents."""

    descriptor = "SymmetryFragmentPairing"

    def get_new_individual(self, parents):
        if len(parents) < 2:
            return None, self.descriptor
        self.last_attempt_count = 1
        from scgo.symmetry.fragment_moves import exchange_core_fragments

        child = exchange_core_fragments(
            parents[0],
            parents[1],
            self.rng,
            **self._core_symmetry_kwargs(include_rmsd=True, include_cf=True),
        )
        label = self.target_point_group or "detected"
        return _finish_individual(
            self,
            child,
            parents[:2],
            f"pairing: symmetry_fragment {label}",
            already_preserved=True,
        )


class DualSymmetricPairing(_SymmetryOperatorBase):
    """Mixer: fragment exchange or AU blend; falls back to the other on failure."""

    descriptor = "DualSymmetricPairing"

    def __init__(
        self,
        primary: Any,
        secondary: Any,
        *,
        primary_probability: float = 0.5,
        rng: Generator | None = None,
        connectivity_factor: ConnectivityFactorInput
        | NormalizedConnectivityFactor
        | None = None,
    ) -> None:
        resolved_cf = connectivity_factor
        if resolved_cf is None:
            resolved_cf = getattr(primary, "connectivity_factor", None)
        if resolved_cf is None:
            resolved_cf = getattr(secondary, "connectivity_factor", None)
        super().__init__(
            system_type=primary.symmetry_system_type,
            target_point_group=primary.target_point_group,
            symmetry_tol=float(primary.symmetry_tol),
            symmetry_rmsd_max=float(primary.symmetry_rmsd_max),
            n_slab=int(primary.symmetry_n_slab),
            n_core=primary.symmetry_n_core,
            adsorbate_definition=primary.symmetry_adsorbate_definition,
            rng=rng,
            connectivity_factor=resolved_cf,
        )
        self.primary = primary
        self.secondary = secondary
        self.primary_probability = float(primary_probability)
        if connectivity_factor is not None:
            for inner in (primary, secondary):
                inner.connectivity_factor = connectivity_factor

    def _accept_geometry(self, arm: Any, indi: Atoms | None) -> bool:
        if indi is None:
            return False
        if (
            isinstance(arm, (SymmetricCorePairing, SymmetryFragmentPairing))
            and getattr(arm, "connectivity_factor", None) == self.connectivity_factor
        ):
            return True
        return exact_operator_child_ok(self, indi)

    def get_new_individual(self, parents):
        first, second = (
            (self.primary, self.secondary)
            if self.rng.random() < self.primary_probability
            else (self.secondary, self.primary)
        )
        indi, desc = first.get_new_individual(parents)
        self.last_attempt_count = int(getattr(first, "last_attempt_count", 0))
        if self._accept_geometry(first, indi):
            return indi, desc
        indi, desc = second.get_new_individual(parents)
        self.last_attempt_count += int(getattr(second, "last_attempt_count", 0))
        if self._accept_geometry(second, indi):
            return indi, desc
        return None, desc


def parent_allows_detected_symmetry(atoms: Atoms) -> bool:
    """True when ``atoms`` is not known C1, infinite, or broken in its symmetry tags."""
    tags = read_symmetry_tags(atoms)
    if TAG_POINT_GROUP not in tags:
        return True
    if is_symmetry_broken(atoms):
        return False
    pg = normalize_point_group(tags.get(TAG_POINT_GROUP))
    if pg is None or pg in INFINITE_POINT_GROUPS or pg == "C1":
        return False
    order = tags.get(TAG_POINT_GROUP_ORDER)
    return order is None or int(order) > 1


def _fragment_attempt_allowed(parents) -> bool:
    """True when neither parent is known low-symmetry / broken / infinite."""
    return len(parents) >= 2 and all(
        parent_allows_detected_symmetry(parent) for parent in parents[:2]
    )


class FragmentThenStructuralPairing:
    """Try detected-group fragment exchange, then cut-and-splice."""

    descriptor = "FragmentThenStructuralPairing"

    def __init__(self, fragment: Any, structural: Any) -> None:
        self.fragment = fragment
        self.structural = structural
        self.last_attempt_count = 0

    def get_new_individual(self, parents):
        self.last_attempt_count = 0
        frag_st = getattr(self.fragment, "symmetry_system_type", None)
        if (
            frag_st is None or point_group_applies(frag_st)
        ) and _fragment_attempt_allowed(parents):
            indi, desc = self.fragment.get_new_individual(parents)
            self.last_attempt_count = int(
                getattr(self.fragment, "last_attempt_count", 0)
            )
            if indi is not None:
                return indi, desc
        indi, desc = self.structural.get_new_individual(parents)
        self.last_attempt_count += int(
            getattr(self.structural, "last_attempt_count", 0)
        )
        return indi, desc


class SymmetryFragmentMutation(_UnarySymmetryMutation):
    """Unary mutation that edits one AU orbit and reconstructs under the group."""

    descriptor = "SymmetryFragmentMutation"

    def mutate(self, atoms: Atoms) -> Atoms | None:
        from scgo.symmetry.fragment_moves import mutate_core_fragment

        self.last_attempt_count = 1
        return mutate_core_fragment(
            atoms,
            self.rng,
            **self._core_symmetry_kwargs(include_rmsd=True, include_cf=True),
        )

    def _mutation_desc(self) -> str:
        label = self.target_point_group or "detected"
        return f"mutation: symmetry_fragment {label}"


class SymmetryOperatorMutation(_UnarySymmetryMutation):
    """Unary mutation that rebuilds under a lower listed subgroup (no target)."""

    descriptor = "SymmetryOperatorMutation"

    def __init__(
        self,
        *,
        system_type: SystemType,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        n_slab: int = 0,
        n_core: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
        rng: Generator | None = None,
        displace_strength: float = 0.25,
        connectivity_factor: ConnectivityFactorInput
        | NormalizedConnectivityFactor
        | None = None,
    ) -> None:
        super().__init__(
            system_type=system_type,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            rng=rng,
            connectivity_factor=connectivity_factor,
        )
        self.displace_strength = float(displace_strength)

    def mutate(self, atoms: Atoms) -> Atoms | None:
        from scgo.symmetry.fragment_moves import mutate_core_operators

        self.last_attempt_count = 1
        return mutate_core_operators(
            atoms,
            self.rng,
            displace_strength=self.displace_strength,
            **self._core_symmetry_kwargs(include_cf=True),
        )

    def _mutation_desc(self) -> str:
        return "mutation: symmetry_operator"
