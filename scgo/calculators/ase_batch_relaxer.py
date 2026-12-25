"""ASE sequential batch relaxer for GA when TorchSim MLIP relaxer is not used."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer

from scgo.calculators.inner_calculator import clear_non_finite_energy_tags
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import get_tag, set_tags
from scgo.symmetry.constraints import (
    PointGroupProjection,
    attach_point_group_constraint,
)
from scgo.system_types.composition import (
    AdsorbateDefinition,
    as_adsorbate_definition,
)
from scgo.utils.helpers import copy_atoms, perform_local_relaxation
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_relax_max_steps(steps: int | None, default_max_steps: int | None) -> int:
    """Resolve effective ``max_steps`` for ``relax_batch`` (raises on ``None`` or ``< 0``)."""
    raw = default_max_steps if steps is None else steps
    if raw is None:
        raise SCGOValidationError(
            "relax_batch requires steps=... when relaxer.max_steps is None."
        )
    resolved = int(raw)
    if resolved < 0:
        raise SCGOValidationError(
            f"relax_batch requires max_steps >= 0, got {resolved}."
        )
    return resolved


def mark_non_finite_energy_tags(
    atoms: Atoms,
    *,
    extra_tags: dict[str, Any] | None = None,
) -> None:
    """Clear stale finite energy tags and record ``non_finite_energy=True``."""
    kvp = atoms.info.get("key_value_pairs")
    for key in ("potential_energy", "raw_score"):
        atoms.info.pop(key, None)
        if isinstance(kvp, dict):
            kvp.pop(key, None)
    tags: dict[str, Any] = dict(extra_tags) if extra_tags else {}
    tags["non_finite_energy"] = True
    set_tags(atoms, **tags)


def finalize_non_finite_atoms_tags(
    atoms: Atoms,
    energy: float,
    *,
    extra_tags: dict[str, Any] | None = None,
    finite_tags: dict[str, Any] | None = None,
    source_label: str = "Relaxation",
) -> bool:
    """Apply finite vs non-finite energy tags on ``atoms``; return whether finite."""
    positions_finite = bool(np.all(np.isfinite(atoms.get_positions())))
    finite_ok = math.isfinite(energy) and positions_finite
    if finite_ok:
        clear_non_finite_energy_tags(atoms)
        if finite_tags:
            set_tags(atoms, **finite_tags)
    else:
        logger.warning(
            "%s produced non-finite output (energy=%r, positions_finite=%s); "
            "omitting potential_energy/raw_score tags.",
            source_label,
            energy,
            positions_finite,
        )
        mark_non_finite_energy_tags(atoms, extra_tags=extra_tags)
    return finite_ok


class AseBatchRelaxer:
    """Relax structures one-by-one with ASE optimizers.

    Used for EMT and other plain ASE calculators, i.e. whenever no batched
    MLIP relaxer is available.

    Args:
        calculator: ASE calculator used for every structure in the batch.
        optimizer: ASE optimizer class (default :class:`ase.optimize.FIRE`).
        force_tol: Force convergence criterion in eV/Å.
        max_steps: Default step cap when ``relax_batch`` is called without
            ``steps``.
        surface_mode: When True, relaxed structures are canonicalized with the
            slab-aware storage frame instead of the gas-phase
            ``wrap()``/``center()`` (which would translate the fixed slab).
        n_slab: Number of leading slab atoms; required by the slab-aware
            canonicalize when ``surface_mode`` is True.
        target_point_group: When set for exact-gas runs, attach a point-group
            projection constraint before each local relaxation.
        symmetry_tol: Geometry tolerance passed to the projection constraint.
        adsorbate_definition: Optional adsorbate layout for core bounds.
    """

    def __init__(
        self,
        calculator: Any,
        *,
        optimizer: type[Optimizer] = FIRE,
        force_tol: float = DEFAULT_FMAX_THRESHOLD,
        max_steps: int | None = DEFAULT_LOCAL_RELAX_STEPS,
        surface_mode: bool = False,
        n_slab: int = 0,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        adsorbate_definition: AdsorbateDefinition | Mapping[str, Any] | None = None,
        preserve_frame: bool = False,
    ) -> None:
        self.calculator = calculator
        self.optimizer = optimizer
        self.force_tol = force_tol
        self.max_steps = max_steps
        self.surface_mode = bool(surface_mode)
        self.n_slab = int(n_slab)
        self.target_point_group = target_point_group
        self.symmetry_tol = float(symmetry_tol)
        self.adsorbate_definition = as_adsorbate_definition(adsorbate_definition)
        self.preserve_frame = bool(preserve_frame)
        self.last_batch_relax_steps: list[int] = []
        self.last_batch_converged: list[bool] = []

    def relax_batch(
        self,
        batch: Sequence[Atoms],
        *,
        steps: int | None = None,
    ) -> list[tuple[float, Atoms]]:
        self.last_batch_relax_steps = []
        self.last_batch_converged = []
        if not batch:
            return []
        n_steps = resolve_relax_max_steps(steps, self.max_steps)
        results: list[tuple[float, Atoms]] = []
        for atoms in batch:
            relaxed = copy_atoms(atoms)
            relaxed.calc = self.calculator
            target_pg = self.target_point_group
            attach_pg = n_steps > 0 and target_pg is not None and not self.surface_mode
            prior_pg = [
                c for c in relaxed.constraints if isinstance(c, PointGroupProjection)
            ]
            attached_pg: PointGroupProjection | None = None
            if attach_pg and target_pg is not None:
                try:
                    if attach_point_group_constraint(
                        relaxed,
                        point_group=target_pg,
                        tol=self.symmetry_tol,
                        n_slab=self.n_slab,
                        n_core=(
                            int(self.adsorbate_definition.n_core)
                            if self.adsorbate_definition is not None
                            else None
                        ),
                        adsorbate_definition=self.adsorbate_definition,
                    ):
                        attached_pg = next(
                            (
                                c
                                for c in reversed(relaxed.constraints)
                                if isinstance(c, PointGroupProjection)
                            ),
                            None,
                        )
                except SCGOValidationError as exc:
                    logger.warning(
                        "Skipping point-group constraint %r: %s",
                        target_pg,
                        exc,
                    )
            energy = perform_local_relaxation(
                relaxed,
                self.calculator,
                self.optimizer,
                fmax=self.force_tol,
                steps=n_steps,
                center_after_relax=not self.surface_mode and not self.preserve_frame,
                surface_mode=self.surface_mode,
                n_slab=self.n_slab,
                preserve_frame=self.preserve_frame,
                assign_penalty_on_non_finite=False,
            )
            if attached_pg is not None:
                kept = [c for c in relaxed.constraints if c is not attached_pg]
                if prior_pg:
                    kept.extend(prior_pg)
                relaxed.set_constraint(kept)
            energy_f = float(energy)
            finite_ok = finalize_non_finite_atoms_tags(
                relaxed,
                energy_f,
                extra_tags={"relax_converged": False} if n_steps > 0 else None,
                source_label="ASE relaxation",
            )
            step_tag = get_tag(relaxed, "relaxation_steps")
            self.last_batch_relax_steps.append(
                int(step_tag) if step_tag is not None else 0
            )
            if n_steps > 0:
                conv_tag = get_tag(relaxed, "relax_converged")
                self.last_batch_converged.append(
                    bool(conv_tag) and finite_ok if conv_tag is not None else False
                )
            results.append((energy_f, relaxed))
        return results
