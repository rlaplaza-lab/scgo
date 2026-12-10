"""TorchSim force reads used by NEB Hessian checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGORuntimeError


def _chunk_atoms_by_budget(
    atoms_list: list[Atoms],
    max_batch_atoms: int | None,
) -> list[list[Atoms]]:
    """Greedily bin ``atoms_list`` so each chunk's summed atom count fits ``max_batch_atoms``."""
    if not atoms_list:
        return []
    if max_batch_atoms is None or int(max_batch_atoms) <= 0:
        return [list(atoms_list)]
    budget = int(max_batch_atoms)
    chunks: list[list[Atoms]] = []
    current: list[Atoms] = []
    current_atoms = 0
    for atoms in atoms_list:
        cost = len(atoms)
        if current and current_atoms + cost > budget:
            chunks.append(current)
            current = []
            current_atoms = 0
        current.append(atoms)
        current_atoms += cost
    if current:
        chunks.append(current)
    return chunks


def forces_from_torchsim_batch(
    relaxer: Any,
    displaced: list[Atoms],
    *,
    max_batch_atoms: int | None = None,
) -> list[np.ndarray]:
    """Forces from zero-step TorchSim batches, chunked by atom budget."""
    budget = max_batch_atoms
    if budget is None:
        raw_budget = getattr(relaxer, "expected_max_atoms", None)
        if (
            isinstance(raw_budget, int)
            and not isinstance(raw_budget, bool)
            and raw_budget > 0
        ):
            budget = raw_budget

    forces_out: list[np.ndarray] = []
    for chunk in _chunk_atoms_by_budget(displaced, budget):
        batch = relaxer.relax_batch(chunk, steps=0)
        for _energy, relaxed_atoms in batch:
            forces = relaxed_atoms.arrays.get("forces")
            if forces is None and relaxed_atoms.calc is not None:
                forces = relaxed_atoms.get_forces()
            if forces is None:
                raise SCGORuntimeError(
                    "TorchSim relax_batch did not return forces for Hessian"
                )
            forces_out.append(np.asarray(forces, dtype=float))
    return forces_out
