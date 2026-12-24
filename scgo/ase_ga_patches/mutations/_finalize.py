"""Shared finalization helper for mutation ``get_new_individual`` methods."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    _CONNECTIVITY_CHECKED_KEY,
    IDENTITY_ATOL,
    preserves_mobile_connectivity,
    resolve_op_connectivity_factor,
)
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.operators import preserve_mutant_symmetry
from scgo.utils.geometry_math import find_mic_fast
from scgo.utils.helpers import copy_atoms, get_composition_counts

__all__ = ["_finalize_mutant", "strip_parent_db_tags"]

_PARENT_DB_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "raw_score",
        "potential_energy",
        "fitness",
        "fitness_strategy",
        "final_id",
        "relaxed",
        "queued",
        "gaid",
        "final_unique_minimum",
        "final_rank",
        "final_written",
        "systems_row_id",
        "origin",
        "generation",
        "ga_eligible",
        "ga_ineligible_reason",
        "non_finite_energy",
        "relaxation_steps",
        "final_fmax",
        "relax_converged",
        "mutation_operator",
        "extinct",
    }
)


_EPHEMERAL_PARENT_INFO_KEYS: tuple[str, ...] = (
    "confid",
    "relax_id",
    "looks_like",
    "n_paired",
    "scgo_validation_complete",
    "_scgo_cached_diversity_fitness",
    "_scgo_entered_unique",
    _CONNECTIVITY_CHECKED_KEY,
)


def strip_parent_db_tags(atoms: Atoms, *, parent_confid: object | None = None) -> None:
    """Remove stale parent DB/score/ephemeral cache tags from a newly proposed child or trial."""
    atoms.calc = None
    for key in _EPHEMERAL_PARENT_INFO_KEYS:
        atoms.info.pop(key, None)
    kvp = atoms.info.get("key_value_pairs")
    if isinstance(kvp, dict):
        for key in _PARENT_DB_SCORE_KEYS:
            kvp.pop(key, None)
    data = atoms.info.get("data")
    if isinstance(data, dict):
        data.pop("parents", None)
    if parent_confid is not None:
        if not isinstance(data, dict):
            data = {}
            atoms.info["data"] = data
        data["parents"] = [parent_confid]


def _finalize_mutant(
    creator: Any,
    parent: Atoms,
    mutant: Any,
    description: str,
) -> tuple[Atoms | None, str]:
    """Finalize a mutated ``Atoms`` object into a new individual.

    ``MutationOperator.get_new_individual`` calls this after ``mutate``.
    ``mutant`` is that result; if it is ``None`` (mutation failed), it is
    returned unchanged alongside ``description``.

    A post-mutation atom-count + stoichiometry guard ensures no mutation silently
    drops, duplicates, or transmutes atoms. Identity geometry and a disconnected
    mobile region are declined (``None``) so the GA does not store no-ops or
    fragments that the production storage gate would reject. Set
    ``allow_disconnected_mobile`` on the operator to skip that connectivity
    decline.
    """
    if mutant is None:
        return mutant, description

    if not isinstance(mutant, Atoms):
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} produced a "
            f"non-Atoms mutant ({type(mutant).__name__})."
        )
    if len(mutant) != len(parent):
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} changed atom "
            f"count: {len(mutant)} vs {len(parent)}."
        )
    mutant_counts = get_composition_counts(mutant.get_chemical_symbols())
    parent_counts = get_composition_counts(parent.get_chemical_symbols())
    if mutant_counts != parent_counts:
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} changed "
            f"stoichiometry: {dict(mutant_counts)} vs {dict(parent_counts)}."
        )
    if not np.all(np.isfinite(mutant.get_positions())):
        return None, description
    # Detach info dicts before preserve_mutant_symmetry so parent metadata is
    # never aliased, stripping only parent-inherited DB/score keys while
    # preserving tags written inside mutate(). Defer initialize_individual
    # until after identity/connectivity rejection.
    connectivity_prechecked = bool(mutant.info.pop(_CONNECTIVITY_CHECKED_KEY, False))
    detached = copy_atoms(mutant)
    strip_parent_db_tags(detached)
    raw_kvp = detached.info.get("key_value_pairs")
    cleaned_kvp: dict[str, Any] = dict(raw_kvp) if isinstance(raw_kvp, dict) else {}
    cleaned_kvp["extinct"] = 0
    detached.info["key_value_pairs"] = cleaned_kvp
    detached.info["data"] = {}
    pre_sym_pos = detached.get_positions()
    mutant = preserve_mutant_symmetry(detached, creator=creator)
    if mutant is None or not np.all(np.isfinite(mutant.get_positions())):
        return None, description

    mutant_pos = mutant.get_positions()
    if bool(np.any(mutant.pbc)):
        delta = mutant_pos - parent.get_positions()
        _, disp = find_mic_fast(delta, mutant.get_cell(), mutant.get_pbc())
        if disp.size == 0 or float(np.max(disp)) <= IDENTITY_ATOL:
            return None, description
    elif np.allclose(
        mutant_pos,
        parent.get_positions(),
        rtol=0.0,
        atol=IDENTITY_ATOL,
    ):
        return None, description

    symmetry_modified_pos = not np.array_equal(mutant_pos, pre_sym_pos)
    n_top = getattr(creator, "n_top", None)
    n_mobile = len(mutant) if n_top is None else int(n_top)
    if (
        n_mobile > 0
        and not getattr(creator, "allow_disconnected_mobile", False)
        and (not connectivity_prechecked or symmetry_modified_pos)
    ):
        mobile = mutant[len(mutant) - n_mobile :]
        policy = getattr(creator, "_policy", None)
        use_mic = bool(getattr(policy, "uses_surface", False))
        if not preserves_mobile_connectivity(
            parent[len(parent) - n_mobile :],
            mobile,
            use_mic=use_mic,
            connectivity_factor=resolve_op_connectivity_factor(creator),
        ):
            return None, description

    preserved_kvp = dict(mutant.info.get("key_value_pairs") or {})
    indi = creator.initialize_individual(parent, mutant)
    if preserved_kvp:
        indi.info.setdefault("key_value_pairs", {}).update(preserved_kvp)
    indi.info["key_value_pairs"]["extinct"] = 0
    indi.info["data"]["parents"] = [parent.info.get("confid")]

    return creator.finalize_individual(indi), description
