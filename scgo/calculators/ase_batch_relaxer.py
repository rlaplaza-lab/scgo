"""ASE sequential batch relaxer for GA when TorchSim MLIP relaxer is not used."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ase import Atoms
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer

from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.constraints import (
    attach_point_group_constraint,
    strip_point_group_constraints,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.utils.helpers import perform_local_relaxation
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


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
        max_steps: int = DEFAULT_LOCAL_RELAX_STEPS,
        surface_mode: bool = False,
        n_slab: int = 0,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        adsorbate_definition: AdsorbateDefinition | None = None,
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
        self.adsorbate_definition = adsorbate_definition
        self.preserve_frame = bool(preserve_frame)

    def relax_batch(
        self,
        batch: Sequence[Atoms],
        *,
        steps: int | None = None,
    ) -> list[tuple[float, Atoms]]:
        n_steps = (
            0
            if (steps is None and self.max_steps is None)
            else (int(self.max_steps) if steps is None else int(steps))
        )
        results: list[tuple[float, Atoms]] = []
        for atoms in batch:
            relaxed = atoms.copy()
            relaxed.calc = self.calculator
            attach_pg = (
                n_steps > 0
                and self.target_point_group is not None
                and not self.surface_mode
            )
            if attach_pg:
                assert self.target_point_group is not None
                try:
                    attach_point_group_constraint(
                        relaxed,
                        point_group=self.target_point_group,
                        tol=self.symmetry_tol,
                        n_slab=self.n_slab,
                        n_core=(
                            int(self.adsorbate_definition.n_core)
                            if self.adsorbate_definition is not None
                            else None
                        ),
                        adsorbate_definition=self.adsorbate_definition,
                    )
                except SCGOValidationError as exc:
                    logger.warning(
                        "Skipping point-group constraint %r: %s",
                        self.target_point_group,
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
            )
            if attach_pg:
                strip_point_group_constraints(relaxed)
            results.append((float(energy), relaxed))
        return results
