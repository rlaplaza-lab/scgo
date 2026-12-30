"""Shared NEB endpoint copy / constraint / validation prep."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from ase import Atoms
from ase.constraints import FixBondLengths

from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.surface.constraints import attach_slab_constraints_from_surface_config
from scgo.system_types import (
    get_system_policy,
    validate_structure_for_system_type,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.ts_runner_kwargs import NebRunConfig


def prepare_neb_endpoints(
    atoms_i: Atoms,
    atoms_j: Atoms,
    neb_cfg: NebRunConfig,
) -> tuple[Atoms, Atoms]:
    """Copy minima endpoints, attach slab FixAtoms, and validate both sides.

    For ``slab_is_search_target`` systems, ``neb_cfg.n_slab`` is the frozen
    prefix (``n_fixed``) used by NEB mobile-block geometry. Validation still
    needs the full slab length as ``n_slab`` plus ``n_slab_deposit=n_fixed`` so
    searchable top-layer atoms are treated as mobile core, not adsorbate.

    Raises:
        SCGOValidationError: Propagated from :func:`validate_structure_for_system_type`
            when an endpoint fails system-type checks.
    """
    react = copy_atoms(atoms_i)
    prod = copy_atoms(atoms_j)
    if neb_cfg.surface_config is not None:
        # The configured layer-clustering threshold (``layer_cluster_threshold_ang``)
        # drives which slab layers count as distinct when FixAtoms layers are
        # resolved; forward it so the TS preset knob has effect.
        attach_slab_constraints_from_surface_config(
            react,
            neb_cfg.surface_config,
            layer_cluster_threshold_ang=neb_cfg.layer_cluster_threshold_ang,
        )
        attach_slab_constraints_from_surface_config(
            prod,
            neb_cfg.surface_config,
            layer_cluster_threshold_ang=neb_cfg.layer_cluster_threshold_ang,
        )
    if (
        neb_cfg.freeze_core_geometry
        and neb_cfg.n_core_mobile is not None
        and int(neb_cfg.n_core_mobile) > 0
    ):
        attach_core_fixatoms(
            react,
            n_slab=int(neb_cfg.n_slab),
            n_core=int(neb_cfg.n_core_mobile),
        )
        attach_core_fixatoms(
            prod,
            n_slab=int(neb_cfg.n_slab),
            n_core=int(neb_cfg.n_core_mobile),
        )
    n_slab_validate = neb_cfg.n_slab
    n_slab_deposit: int | None = None
    if neb_cfg.surface_config is not None:
        n_slab_full = len(neb_cfg.surface_config.slab)
        n_slab_validate = n_slab_full
        if (
            get_system_policy(neb_cfg.system_type).slab_is_search_target
            and int(neb_cfg.n_slab) < n_slab_full
        ):
            n_slab_deposit = int(neb_cfg.n_slab)
    validation = neb_cfg.to_validation_policy(n_slab_deposit=n_slab_deposit)
    for ep in (react, prod):
        validate_structure_for_system_type(
            ep,
            system_type=neb_cfg.system_type,
            surface_config=neb_cfg.surface_config,
            n_slab=n_slab_validate,
            adsorbate_definition=neb_cfg.adsorbate_definition,
            validation=validation,
            rewrite_point_group=False,
        )
    return react, prod


def _align_fixbondlengths_to_reactant(
    target: Atoms,
    react_constraints: Sequence[Any],
    *,
    source_constraints: Sequence[Any] | None = None,
) -> None:
    """Re-align ``FixBondLengths`` on ``target`` to reactant's atom-index frame.

    Any ``FixBondLengths`` on ``source_constraints`` (which are indexed in the
    unpermuted product frame) are stripped, and reactant ``FixBondLengths`` are
    always grafted when present so every image along the band freezes the same
    bonds even when the product had no ``FixBondLengths``.
    """
    src = list(target.constraints if source_constraints is None else source_constraints)
    react_fbl = [c for c in react_constraints if isinstance(c, FixBondLengths)]
    non_fbl = [deepcopy(c) for c in src if not isinstance(c, FixBondLengths)]
    if react_fbl:
        target.set_constraint(non_fbl + [deepcopy(c) for c in react_fbl])
    elif source_constraints is not None or any(
        isinstance(c, FixBondLengths) for c in src
    ):
        target.set_constraint(non_fbl)


def apply_endpoint_constraints_to_band(
    images: list[Atoms],
    react_ep: Atoms,
    prod_ep: Atoms,
) -> None:
    """Copy endpoint constraints onto a prebuilt band (interiors follow the reactant).

    Each image receives independent deep copies of the constraints so mutable
    constraints (such as ``FixBondLengths``) are never shared across images.
    When ``images[-1]`` was aligned into ``react_ep``'s atom-index order,
    ``FixBondLengths`` are taken from ``react_ep`` rather than unpermuted
    ``prod_ep`` so frozen bond pairs stay attached to the aligned atoms.
    """
    if len(images) < 2:
        return
    react_constraints = list(react_ep.constraints)
    prod_constraints = list(prod_ep.constraints)
    if react_constraints:
        images[0].set_constraint([deepcopy(c) for c in react_constraints])
        for img in images[1:-1]:
            img.set_constraint([deepcopy(c) for c in react_constraints])
    if prod_constraints:
        _align_fixbondlengths_to_reactant(
            images[-1], react_constraints, source_constraints=prod_constraints
        )
    elif react_constraints and not images[-1].constraints:
        images[-1].set_constraint([deepcopy(c) for c in react_constraints])
