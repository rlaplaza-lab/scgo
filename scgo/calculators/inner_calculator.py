"""ASE calculator that forwards ``calculate`` to a wrapped inner calculator."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from scgo.exceptions import SCGOConfigurationError, SCGORuntimeError
from scgo.utils.cuda import release_gpu_memory


def prepare_hessian_atoms(calc: Calculator, atoms: Atoms | None) -> Atoms | None:
    """Resolve target ``Atoms`` for ``calc.get_hessian`` and return an unconstrained copy.

    Returns ``None`` when ``len(target) == 0`` so callers can return an empty ``(0, 0)`` matrix.
    """
    target = atoms if atoms is not None else calc.atoms
    if target is None:
        raise SCGOConfigurationError(
            f"Atoms object must be provided or attached before calling "
            f"{type(calc).__name__}.get_hessian()."
        )
    if len(target) == 0:
        return None
    clean = target.copy()
    clean.constraints = []
    return clean


def finalize_analytical_hessian(
    raw_hessian: Any,
    n_atoms: int,
    *,
    device: object | None = None,
    results_to_clear: Any = None,
    modules_to_zero_grad: Sequence[Any] = (),
) -> np.ndarray:
    """Copy ``raw_hessian`` to a symmetrized ``(3N, 3N)`` ``float64`` array and release autograd memory."""
    hess = (
        np.asarray(raw_hessian, dtype=np.float64)
        .copy()
        .reshape(3 * n_atoms, 3 * n_atoms)
    )
    if isinstance(results_to_clear, dict):
        results_to_clear.clear()
    for mod in modules_to_zero_grad:
        if mod is not None and hasattr(mod, "parameters"):
            for param in mod.parameters():
                param.grad = None
    if device is not None and str(device).startswith("cuda"):
        release_gpu_memory()
    else:
        gc.collect()
    return 0.5 * (hess + hess.T)


class InnerDelegatingCalculator(Calculator):
    _inner: Calculator | None = None

    def _install_inner(self, inner: Calculator) -> None:
        self._inner = inner
        self.implemented_properties = list(inner.implemented_properties)

    def reset(self) -> None:
        super().reset()
        if self._inner is not None:
            self._inner.reset()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        if self._inner is None:
            raise SCGORuntimeError(
                f"{type(self).__name__} has no inner calculator installed."
            )
        if properties is None:
            properties = self.implemented_properties
        super().calculate(atoms, properties, system_changes)
        self._inner.calculate(
            atoms=self.atoms,
            properties=properties,
            system_changes=system_changes,
        )
        self.results = dict(self._inner.results)
